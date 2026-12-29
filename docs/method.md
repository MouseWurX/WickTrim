# How WickTrim works

This is the short version of the [technical report](https://huggingface.co/spaces/MouseWurX/WickTrim-paper). [From the method to the code](method-to-code.md)
names the function behind each step.

```mermaid
flowchart LR
    A[Read<br/>what goes into<br/>each weight] --> B[Sweep<br/>every part alone<br/>at every size]
    B --> C[Check<br/>do the parts<br/>add up?]
    C --> D[Plan<br/>least drift for<br/>the exact bytes]
    D --> G[Gate<br/>does it beat the<br/>finished rivals?<br/>if not, stop]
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

**One output layer.** Some models are published with their word embeddings twice, once as the output layer. The file then holds them once, as llama.cpp allows.

**Sweep.** Every part of the model is squeezed alone, at every size it can be written in, on the real model in llama.cpp, and the KL divergence is read
([`part_sweep.py`](../src/wicktrim/scripts/part_sweep.py)). The list of parts comes from the model's own file: every matrix of every layer, the word embeddings and the output head. A part's price is
its own test. Nothing is calculated, scaled, shared out or read off between two sizes. If one test is missing there are no prices, and no option skips that. What can't be
squeezed or can't be measured is listed with its reason and stays at full size.

**The words.** All texts are cut into pieces once ([`words.py`](../src/wicktrim/scripts/words.py)), and the single tests, the whole layouts and the finished files are scored on words that were cut the same way. A
chat model reads every piece inside a turn of its own, as the answer to "Say something.", because some guess plain text badly outside of one. The program reads both ways first, and keeps plain text only if the
model is clearly better at it. Each part is tested on six pieces of 384 words of each kind of text. The opening of a piece and the 32 words after it are not scored.

**The texts.** Seven kinds: Wikipedia, source code, medicine, science and engineering, math, chats in which the assistant calls functions, and long chats ([`text.py`](../src/wicktrim/text.py), sources in [CREDITS.md](../CREDITS.md)). Each comes in three parts that share no
project, article, book or function: one for the importance matrix and the rounding, one for the prices, one for the check against the rivals and the last test. In a chat with functions, the model's own template writes the list of functions, the calls and the answers, and only what the
assistant says or calls is scored. Those pieces are 768 words long, because much of them is the list.

All seven must also be in the text that the importance matrix and the rounding learn from. They are counted by name, and `make` stops if any kind has under 2% of the words that count: once before the model is fetched, and again on the finished text. With our own text the two kinds of chats have about 5% each and the
other five 16% to 19%. Why: on LFM2 8B at 1.8 bits, choosing without tool calls and math in the text cost 21 to 28 of 164 right answers for squeezing alone (102, against 123 and 130), though how chats were scored changed at the same time. A kind of job that is not among the seven,
such as everyday chat, is only covered if you give your own prompts.

**Long chats.** Losses can build up with the length of what was read, so one text is the work of a coding agent on real bug reports, some 60 turns a chat. A part is tested on the first 4,096 tokens of two of them, plans and finished files on the first 8,192 of eight. Only what the assistant says in the second half counts, when it has read thousands of
tokens already. What a tool sent back is cut to a page of 3,000 letters, and the orders that all these chats began with are left out. A model that can't read that far gets shorter pieces.

**Pictures.** A model that can see has a second file, its picture reader, which llama.cpp calls `mmproj`. Whether a model can see is read from its own config and the names of its weights, and then nothing can be left out: `make` stops without a picture reader to test. Each of its matrices is
squeezed alone at every size like the rest, and every matrix of the model is tested once more on questions about pictures ([`pictures.py`](../src/wicktrim/pictures.py)). There are 48 pictures: 24 that we drew (charts, forms, tables, screens, diagrams) and 24 photos. Twelve are for the picture reader's importance matrix, twelve for the prices and for checking the rounding, and
24 for the check against the rivals and the last test. The full model answers first, and its own answers are what every test reads. A price counts pictures as one more text, as heavy as each of the others. A size is always both files together.

**The reader.** Squeezing a matrix of layer 20 changes nothing before layer 20, so a test starts at the layer it changes ([`part_read.py`](../src/wicktrim/scripts/part_read.py)). It runs in PyTorch, squeezes with llama.cpp's own library, and
uses 32-bit arithmetic: in 16 bits the reading alone added more error than many parts do. On Qwen3 0.6B and four processor cores a test takes about 7 seconds. It took 80 when llama.cpp read four times as many words from the
start. A graphics card keeps the full model's reading of as many texts as fit, so that each matrix is squeezed once and not once a text, and the next ones are squeezed while it reads. Before the rest is run, its first eight tests are done over in llama.cpp itself and must agree within 10%. A model it can't follow to the bit, and every model with experts, is read by llama.cpp
([`part_sweep.cpp`](../src/wicktrim/scripts/part_sweep.cpp)), which takes longer. llama.cpp reads the full model from a 32-bit copy, because it multiplies a 16-bit file in 16 bits, on a processor
and on a graphics card. On an RTX 4090 that alone added 0.00005 to 0.00008 to every score of Qwen3 0.6B, as much as some whole parts cost at 4 bits. A card too small for the 32-bit copy is told to multiply the 16-bit file in 32 bits (`GGML_CUDA_CUBLAS_COMPUTE_TYPE`).
On Qwen3 0.6B and 1.7B that came within 0.000003 of the 32-bit file's scores on an RTX 5070 Ti, where the 16-bit file without it was 0.00005 off. **It does not cover experts:** by the code of the llama.cpp we build on, what goes into a 16-bit expert is still
rounded to 16 bits. On Granite 1B that added about 0.0004 to a score.

**A start that is squeezed already.** If the full weights don't fit in your computer, the tests can start from a finished file, best a Q5_K_M, Q6_K or Q8_0 (`part_sweep.py arms --squeezed-start`). It stays on the drive, and memory and card hold what fits. Each part is squeezed further from what that file holds, at every size as always, and scored against that file. Sizes
as fine as the file's own can't be told from it, so their prices are the last coarser size's, times how much finer they round. On two small models such plans came out level with plans from the full weights ([study 57](studies.md#57-planning-from-a-squeezed-start)). On Dory2.0 4B the Q5 start cost 4 to 6% ([study 58](studies.md#58-dory20-planned-at-home)). The finished file is still made from the full weights, which don't have to fit for that. Engines round what they multiply a squeezed weight with
to 8 bits, which adds the same small error to every test of a part. Its test at the finest size shows that error alone, so it comes off the others. A graphics card used through Vulkan doesn't need that: there the program has the engine multiply in 32 bits, and
the error is gone (one card tried, an RTX 3060). `make` doesn't offer this yet.

A price is the mean over the seven texts, and all count the same. They are asked for by name: a test that is missing on any one counts as not done, and nothing is planned. If you give your own prompts, the model's answers to them are an eighth text that counts as much as each of the others. On some models one text's errors are ten times the other's, and a plain mean would let it
decide alone.

**The plan may not lose on any text,** and the lowest sum can lose one of them while it is far ahead on the rest. So each rival's layout is read as a whole model first, on the words the parts were tested on. If the plan isn't foretold to
drift at least 10% less than the closest rival on every text, the texts where it leads least get more weight and it plans again, up to 40 times, and the plan with the best worst text is kept. This only steers the plan. Whether it wins is still
measured afterwards, on other text, against the rivals' finished files. A rival with a type we don't test can't be read this way; the program says so and
goes by the others.

**A second round of tests, for small files.** In a model squeezed hard, errors work on each other, and a part tested alone can't show that. So under 3 bits a weight, parts are tested once more from inside the chosen plan: the whole model squeezed as planned, and one part moved up to two sizes
up or down. This is only done where another size nearly won, and it comes on top of the first round, never instead of it. What the second round says differently goes into the prices by half, and only as far as the pieces of text agree on it. That gives one more plan, and all plans are then read as whole models as before. On Qwen3 0.6B at 2.8 bits it took off 9.6% of the drift, and above 3 bits nothing, so it isn't done there
([study 56](studies.md#56-a-second-round-of-tests-from-inside-the-plan)).

In a model with experts, each part is tested with the experts that the full model picked. Otherwise any change at all flips some picks, and that same error would sit in the price of every part,
though a finished file has it once. We compared both ways on Granite 3.1 1B (32 experts, 42 matrices of six layers at Q4_K, on a processor, 600 words of each text). With the picks held, the single tests
added up to 0.96 to 1.40 times whole layouts read the same way, and to 0.69 to 0.91 times the layouts as they really run. With the model free to pick, they added up to 1.30 to 2.37 times. On a full-size model this
is unproven in our lab, as we have yet to test.

It takes long: 24 tests for every matrix whose rows fit every type. A model with 300 matrices needs some 7,200. Three new types that few programs can run yet, NVFP4, F8_E4M3 and PTQ1_0, are not tested and not used.

**Check.** The summed prices are held against four whole layouts: every part squeezed about as hard as the file asked for, every part one step harder, and that harder step in only the front or only the back half.
Here the model picks its experts itself, as a finished file does, and a fifth layout, all parts at 8 bits, shows what flipped picks cost once. If the sums are off by more than 1.5
times after one common factor, or come to more than twice what the layouts measure, or put two layouts in the wrong order, no plan is made.

The front and back layouts also show whether one half of the layers is priced too low against the other, on each text by itself. Up to 1.5 times is let through. Up to 2 times, there is a second price table with that put right, and both
tables get a plan. Past 2 times the run stops.

**Under 3 bits a weight the check can't stop the run, and the plan has to win instead.** There errors work on each other, and two of those layouts are close to broken files. On Qwen3 0.6B at 2.8 bits this check said no to a plan that drifts 42% less than llama.cpp's own planner's file on unseen text
([study 56](studies.md#the-check-that-stopped-small-files)). So where the parts don't add up at such a size, a plan is only taken if its whole model drifts less than every file of the same size that it has to beat, on the words the parts were tested on. The check on new text, before the rounding, stays as it is.

**The plan as a whole model.** Before a file is written, each plan is read as a whole: every matrix squeezed at once, on the words the parts were tested on. The plan that costs least is taken. If it costs more than 1.5 times what
its parts foretold, on any text, the run stops. Under 3 bits, where the parts didn't add up, that forecast is worth little, and the files to beat are the measure, as above.

> **Why so strict.** Until 24 December 2026 we calculated the prices, from $`H_{in}`$ and $`H_{out}`$, and checked them on a few layers:
>
> ```math
> \mathrm{drift}(\Delta W) = \frac{n}{2 \cdot \mathrm{words}}\,\mathrm{tr}\!\left(H_{out}\,\Delta W\,H_{in}\,\Delta W^\top\right)
> ```
>
> On Glimmer that ranked layers wrongly by up to 702 times. On Dory2 one stretch of layers was priced 100 to 300 times too high, and eight files came out worse than another maker's.
> All the files on our model pages up to that day were planned that way, with corrections. None of them had every part tested.

**What was squeezed for real for each published file.** The check on a few layers came in after Glimmer's first plan failed, so not every file had it:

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

None of these runs squeezed every part, and Qwen 4's prices were calculated on its Uncensored version. [Studies 49 to 52](studies.md#49-the-program-start-to-finish-on-a-whole-small-model) show what that is worth on small models.

About half of the text behind those prices was job chats and half wikitext-2. A chat is partly prompt, so most of the words that counted were Wikipedia text, not job replies. For NemoChonk we kept only the diagonal of $`H_{out}`$, because the full
matrices were too big.

Tried in full on Qwen3 0.6B on a processor, before the shorter versions were removed: 13 mixed plans in the range one would ship (KL divergence 0.02 to 0.7) came out within 23% of what was foretold, none in the wrong order.
Squeezed far harder (half the model at 2 bits, 1.2 to 1.8) they were up to 1.7 times off, because damage then multiplies. At the size of llama.cpp's own IQ3_XXS, on unseen text, the plan scored 0.24 (wiki)
and 0.21 (code) against 0.73 and 0.77. That is one small model. A full-size model is unproven in our lab, as we have yet to test.

**Plan.** Each matrix has a ladder of types, each with its bytes and its drift. Only sizes the matrix was tested at are on it. The planner starts everyone at the bottom, buys the upgrade that saves the most
drift per byte until the budget is spent, and then tries swaps. The budget is the bytes llama.cpp's own recipe spends on the same matrices.

**Gate.** Rounding is the slow part, so the plan has to earn it first ([`plan_gate.py`](../src/wicktrim/scripts/plan_gate.py)). Our first 11.5 GB Glimmer file is why: it cost a full run and came out behind
another maker's file of its size. Three checks, in this order:

1. The tests are counted again from the files. One missing, or one plan entry at a size that was not tested, and the run stops.
2. With ordinary rounding, the plan must win against each rival's finished file, the file itself, at the same size. The plan's file may be at most 1% bigger; it may be smaller, which gets it no help. It has to win clearly overall and may not be worse on any text ([the rule](#the-rule-for-winning)).
3. Our rounding, on three layers alone, must take off at least 2% on every text. If it doesn't, the file keeps ordinary rounding.

If 1 or 2 fails, nothing is rounded, and there is no option to go on. The rounding script asks the gate itself. The judging texts are ones that no plan, price or rounding has read, and the script
refuses them if more than 1% of their passages are also in one that was.

**Round.** llama.cpp rounds each column of a weight on its own. We search the codes, signs and scales again by coordinate descent, looking at how the columns
act together, and minimise $`\mathrm{tr}(\Delta W\,H_{in}\,\Delta W^\top)`$. The result is used only if it measures closer than the file before it.
The output layer is rounded this way too, and so are the matrices around a loop in models that run some of their layers several times for each word (NVIDIA's Dory2). A matrix that reads the loop's own number instead of a word sees too few different inputs, and keeps
llama.cpp's rounding. So does the word embedding, and every weight in Q2_K, Q3_K, Q4_0, Q4_1, Q5_1, Q8_0 or Q1_0, types this search doesn't know.

This is a search for a better rounding, not proof of the best one. It lowers the error on the inputs each matrix sees, which is not the same as the model's own drift: on one Glimmer file it helped code and hurt Wikipedia
([study 43](studies.md#43-where-glimmers-wikipedia-loss-comes-from)). It is not weighted by jobs. For our large models it read wikitext-2's train part and our own source code. NemoChonk's also read the text behind the prices, and
the newest Glimmer files read code in 14 languages.

At 2 and 3 bits this rounding leaves each row a little too short. [`stretch.py`](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/glimmer-two/stretch.py) can put some or all of that length back by changing only the scales. It helped our 10.67 and 11.50 GB Glimmer files and
harmed others ([study 47](studies.md#47-rows-stretched-back-to-full-length)), so it is not part of the program. Always score a file both ways.

**Test.** The finished file meets llama.cpp's files of the same size, on all seven kinds of text, none of which a plan, price or rounding has read. The gate has read them, but only to say go or stop.

| The report says | When |
|---|---|
| better | against every other file it met, it wins clearly overall and is worse on no text, by [the same rule](#the-rule-for-winning) as the gate |
| slower | the same, but it writes at under 90% of another file's speed |
| tie | no clear difference: use the llama.cpp file |
| worse | another file is closer on one of the texts by more than the noise, or overall: use that one |
| broken | it fails a simple question the full model answers |

## The rule for winning

One definition ([`keep_rule.py`](../src/wicktrim/scripts/keep_rule.py)), used by the gate and by the report:

- On each text, take our drift as a share of the other file's. *Overall* is the geometric mean of those shares, so every text counts the same, and 10% better on one cancels 10% worse on another. Pictures are one more text if the model can see.
- **Clearly overall** means at least 2% less drift, and more than twice the noise of that overall number.
- **Not worse on any text** means that we may be behind there by no more than twice the noise of that text, and never by more than 2%, however noisy it is.
- The noise comes from the differences piece by piece when both files' pieces were kept. When only a mean and an error are left, it comes from both errors together, which is larger.

Until noon on 25 December 2026 a plan had to be 2% ahead on every single text. No score on all seven texts of a full-size file had been made when this changed.

## How it relates to other work

| | Chooses types | Scores a choice by | Rounding | Runs in stock llama.cpp |
|---|---|---|---|---|
| llama.cpp recipes | by a fixed recipe | nothing | importance matrix | yes |
| **WickTrim** | per tensor, exact bytes | each part's measured drift, at every size | importance matrix, then our learned rounding | yes |
| [NariQ](https://arxiv.org/abs/2611.26157) | per tensor, exact bytes | masked loss | YAQA on trellis codes | no |
| [RCO](https://arxiv.org/abs/2605.00649) with [GSQ](https://arxiv.org/abs/2604.18556) | by its planner, for a target of bits | its own score | learned, by gradient | yes |

At 3 bits our files are [comparable to the public GSQ-RCO files: ahead of some and behind others](results.md#against-gsq-rco). We have not measured WickTrim against files published by the
NariQ authors.

**Cuts and bits as one choice.** The paper describes removing an expert as the 0-bit step of the same plan. This program makes no cuts. The ideas behind it were already out there. The budget follows NariQ and RCO, which we knew, and an appendix of RCO's paper also lets each expert be pruned or given 2 to 5 bits.
We wrote our version on 29 November 2026 without knowing of four others: [Bayesian Bits](https://arxiv.org/abs/2005.07093) (2020),
[ProQuant](https://arxiv.org/abs/2610.30779) (October 2026) and [DartMoQP](https://arxiv.org/abs/2612.18252) (December 2026) also make a cut the 0-bit choice, and [Collaborative Compression](https://arxiv.org/abs/2509.25689) (2025) cuts experts and then mixes llama.cpp's types under a memory budget.
We learned of them on 28 December 2026. They all tested their cuts and we have not, so we make no claim to be better.
