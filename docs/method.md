# How WickTrim works

This is the short version of the [technical report](https://huggingface.co/spaces/MouseWurX/WickTrim-paper). [From the method to the code](method-to-code.md)
names the function behind each step.

```mermaid
flowchart LR
    A[Read<br/>what each weight sees<br/>and what it affects] --> B[Price<br/>every weight at<br/>every type]
    B --> C[Check<br/>some parts<br/>for real]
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

Here $`g`$ is the gradient, at the layer's output, of the model's own next-word loss. With your own prompts, $`H_{out}`$ skips the words the model only
reads: the prompt and the chat template. Plain text is mixed in and counted in full, and $`H_{in}`$ counts every word. The paper calls this the Masked Job Fisher.

For our large models about half of the text was job chats and half wikitext-2. A chat is partly prompt, so most of the words that counted were Wikipedia text, not job replies. For NemoChonk we kept only the diagonal of $`H_{out}`$, because the full
matrices were too big. An expert seen on fewer than 128 words uses its layer's average.

**Price.** A price is a calculation, not a test. llama.cpp writes every weight matrix at every candidate type, from about 2 to 8 bits. The two records turn each rounding error into an
estimate of drift, with $`n`$ the words that reached the layer:

```math
\mathrm{drift}(\Delta W) = \frac{n}{2 \cdot \mathrm{words}}\,\mathrm{tr}\!\left(H_{out}\,\Delta W\,H_{in}\,\Delta W^\top\right)
```

The output head and the word embeddings sit outside the layers. The head's price is the real KL divergence with only the head squeezed, and an embedding's
comes from the gradient at each word read.

So the rounding errors come from real files, but the drift is estimated. Most of our published files then got our own rounding, which changes the error, and Qwen 4's prices come from its Uncensored version.

**Check.** The estimate prices each layer alone, and on one model it ranked the layers wrongly by up to 702 times. So the program squeezes six single layers
for real. If the estimates and the measurements disagree by more than 8 times, the prices are put on the measured scale first.

We added this check after Glimmer's first plan failed, and our published files didn't all have it:

| Files | Squeezed for real before the plan |
|---|---|
| Qwen 4, all eight | nothing |
| Glimmer 15.26, 16.94 and 19.81 GB | 6 of 52 layers, one at a time |
| Glimmer 10.67, 11.50 and 14.10 GB | the same 6 layers, and 12 groups of matrices |
| Cascade 14.31 GB, and the 15.19, 16.00 and 17.00 GB mixes | all 23 expert layers, one at a time. How space is split inside a layer is calculated |
| Cascade 17.98, 18.90 and 22.57 GB | no plan: every expert has one type |
| NemoChonk 29.83, 33.99 and 45.92 GB | 8 of 28 expert layers |
| NemoChonk 27.32 GB | the same 8 for its experts, and the other parts in groups |
| NemoChonk 39.99 GB | no plan: every expert has one type |

None of these runs squeezed every part. [Studies 49 to 52](studies.md#49-the-program-start-to-finish-on-a-whole-small-model) show what that is worth on small models.

**Plan.** Each matrix has a ladder of types, each with its bytes and its drift. The planner starts everyone at the bottom, buys the upgrade that saves the most
drift per byte until the budget is spent, and then tries swaps. The budget is the bytes llama.cpp's own recipe spends on the same matrices.

**Gate.** Rounding is the slow part, so the plan has to earn it first ([`plan_gate.py`](../src/wicktrim/scripts/plan_gate.py)). Our first 11.5 GB Glimmer file is why: it cost a full run and came out behind
another maker's file of its size. Three checks, each on Wikipedia text and on source code:

1. Groups of weights are squeezed one step further, one group at a time. Where the real KL divergence disagrees with the prices, the prices are corrected and the plan is made
   again. The new plan is used only if it measures closer.
2. With ordinary rounding, the plan must drift at least 2% less than the best rival's types in the same bytes, on both texts.
3. Our rounding, on three layers alone, must take off at least 2% on both texts. If it doesn't, the file keeps ordinary rounding.

If the second check fails, the run stops and says why. The judging texts are ones that no plan, price or rounding has read, and the script refuses them if they share passages with those that were.

**Round.** llama.cpp rounds each column of a weight on its own. We search the codes, signs and scales again by coordinate descent, looking at how the columns
act together, and minimise $`\mathrm{tr}(\Delta W\,H_{in}\,\Delta W^\top)`$. The result is used only if it measures closer than the file before it.

This is a search for a better rounding, not proof of the best one. It lowers the error on the inputs each matrix sees, which is not the same as the model's own drift: on one Glimmer file it helped code and hurt Wikipedia
([study 43](studies.md#43-where-glimmers-wikipedia-loss-comes-from)). It is not weighted by jobs. For our large models it read wikitext-2's train part and our own source code. NemoChonk's also read the text behind the prices, and
the newest Glimmer files read code in 14 languages.

At 2 and 3 bits this rounding leaves each row a little too short. [`stretch.py`](../runs/glimmer-two/stretch.py) can put some or all of that length back by changing only the scales. It helped our 10.67 and 11.50 GB Glimmer files and
harmed others ([study 47](studies.md#47-rows-stretched-back-to-full-length)), so it is not part of the program. Always score a file both ways.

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
| **WickTrim** | per tensor, exact bytes | two-sided estimate of drift, corrected by real tests of some parts | importance matrix, then our learned rounding | yes |
| [NariQ](https://arxiv.org/abs/2611.26157) | per tensor, exact bytes | masked loss | YAQA on trellis codes | no |
| [RCO](https://arxiv.org/abs/2605.00649) with [GSQ](https://arxiv.org/abs/2604.18556) | by its planner, for a target of bits | its own score | learned, by gradient | yes |

At 3 bits our files are [comparable to the public GSQ-RCO files: ahead of some and behind others](results.md#against-gsq-rco). We have not measured WickTrim against files published by the
NariQ authors.
