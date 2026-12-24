# How WickTrim works

This is the short version of the [technical report](https://huggingface.co/spaces/MouseWurX/WickTrim-paper). [From the method to the code](method-to-code.md)
names the function behind each step.

```mermaid
flowchart LR
    A[Read<br/>what each weight sees<br/>and what it affects] --> B[Price<br/>every weight at<br/>every type]
    B --> C[Check<br/>six layers<br/>for real]
    C --> D[Plan<br/>least drift for<br/>the exact bytes]
    D --> G[Gate<br/>would it win?<br/>if not, stop]
    G --> E[Round<br/>better codes,<br/>same bytes]
    E --> F[Test<br/>against llama.cpp's<br/>own files]
```

**Drift is the currency.** Every choice is judged by how far it moves the model's next-word odds from the full model's, not by how
close the stored numbers look.

**Read.** A layer computes $`y = Wx`$. How much a rounding error $`\Delta W`$ hurts depends on what comes in and on what the output is used
for, so the model reads text once and records both sides for every weight matrix:

```math
H_{in} = \mathbb{E}\,[x x^\top] \qquad\qquad H_{out} = \mathbb{E}\,[g g^\top]
```

Here $`g`$ is the gradient, at the layer's output, of the model's own next-word loss. With your own prompts, only the words the model wrote itself
count: not the prompt, and not the chat template. The paper calls this the Masked Job Fisher.

**Price.** llama.cpp writes every weight matrix at every candidate type, from about 2 to 8 bits. The two records turn each rounding error into an
estimate of drift, with $`n`$ the words that reached the layer:

```math
\mathrm{drift}(\Delta W) = \frac{n}{2 \cdot \mathrm{words}}\,\mathrm{tr}\!\left(H_{out}\,\Delta W\,H_{in}\,\Delta W^\top\right)
```

The output head and the word embeddings sit outside the layers. The head's price is the real KL divergence with only the head squeezed, and an embedding's
comes from the gradient at each word read.

**Check.** The estimate prices each layer alone, and on one model it ranked the layers wrongly by up to 702 times. So six single layers are squeezed
for real. If the estimates and the measurements disagree by more than 8 times, the prices are put on the measured scale first.

**Sweep.** That check looks at six layers, and it can be left out: on Dory2 one stretch of layers was priced 100 to 300 times too high, and eight files came out worse
than another maker's. [`part_sweep.py`](../src/wicktrim/scripts/part_sweep.py) measures instead. It starts from the file's whole list of tensors, squeezes one part at a time on the
real model in llama.cpp, and reads the KL divergence: every kind of matrix in the front, middle and back at every width, and every layer at three (`--once`: every matrix alone at about 3 bits instead of the layers; `--each`: every matrix alone at every width).
Whatever can't be measured or squeezed is listed with the reason, and a tensor with neither stops the run. A calculated price may only share a measured
cost between matrices. Then the summed prices are held against real mixed plans, and no plan is made if they don't foretell them.
Tried on Qwen3 0.6B on a processor (264 tests, two texts): 13 mixed plans in the range one would ship (KL divergence 0.02 to 0.7) came out within 23% of what was foretold, none in the wrong order.
Squeezed far harder (half the model at 2 bits, 1.2 to 1.8) they were up to 1.7 times off, because damage then multiplies. So hold the prices against plans like the ones you mean to
make; `cover` stops a plan squeezed harder than those. At the size of llama.cpp's own IQ3_XXS, on unseen text, the plan scored 0.24 (wiki) and 0.21 (code) against 0.73 and 0.77, one small model only.
Every matrix was then tested alone at 2 bits. A single matrix's price was typically 20% off (at worst 4 times) from the layers' halves, and 13% (at worst 2.1 times) with `--once`; plans made
either way scored the same.

**Plan.** Each matrix has a ladder of types, each with its bytes and its drift. The planner starts everyone at the bottom, buys the upgrade that saves the most
drift per byte until the budget is spent, and then tries swaps. The budget is the bytes llama.cpp's own recipe spends on the same matrices.

**Gate.** Rounding is the slow part, so the plan has to earn it first ([`plan_gate.py`](../src/wicktrim/scripts/plan_gate.py)). Our own 11.5 GB Glimmer file is why: it cost a full run and came out behind
another maker's file of its size. Three checks, each on Wikipedia text and on source code:

Before these, the prices' own claim is tested: if they call the plan far better than the rival's types and the model does not, they rank the layers wrongly, and the run stops there.

1. Groups of weights are squeezed one step further, one group at a time. Where the real KL divergence disagrees with the prices, the prices are corrected and the plan is made
   again. The new plan is used only if it measures closer.
2. With ordinary rounding, the plan must drift at least 2% less than the best rival's types in the same bytes, on both texts.
3. Our rounding, on three layers alone, must take off at least 2% on both texts. If it doesn't, the file keeps ordinary rounding.

If the second check fails, the run stops and says why. The judging texts are ones that no plan, price or rounding has read, and the script refuses them if they share passages with those that were.

**Round.** llama.cpp rounds each column of a weight on its own. We search the codes, signs and scales again by coordinate descent, looking at how the columns
act together, and minimise $`\mathrm{tr}(\Delta W\,H_{in}\,\Delta W^\top)`$. The result is used only if it measures closer than the file before it.

**Test.** The finished file meets llama.cpp's files of the same size, on Wikipedia text and on source code that no plan, price or rounding has read. The gate has read them, but only to say go or stop.

| The report says | When |
|---|---|
| better | closer than every other file it met, by more than the error of the test, on Wikipedia text or on code and further on neither |
| slower | the same, but it writes at under 90% of another file's speed |
| tie | no clear difference: use the llama.cpp file |
| worse | another file is closer on one of the texts: use that one |
| broken | it fails a simple question the full model answers |

## How it relates to other work

| | Chooses types | Scores a choice by | Rounding | Runs in stock llama.cpp |
|---|---|---|---|---|
| llama.cpp recipes | by a fixed recipe | nothing | importance matrix | yes |
| **WickTrim** | per tensor, exact bytes | two-sided drift, checked on real layers | importance matrix, then our learned rounding | yes |
| [NariQ](https://arxiv.org/abs/2611.26157) | per tensor, exact bytes | masked loss | YAQA on trellis codes | no |
| [RCO](https://arxiv.org/abs/2605.00649) with [GSQ](https://arxiv.org/abs/2604.18556) | by its planner, for a target of bits | its own score | learned, by gradient | yes |

At 3 bits our files are [comparable to the public GSQ-RCO files: ahead of some and behind others](results.md#against-gsq-rco). We have not measured WickTrim against files published by the
NariQ authors.
