---
title: WickTrim technical report
emoji: 🕯️
colorFrom: yellow
colorTo: red
sdk: static
pinned: true
short_description: WickTrim, cuts and bits from one byte budget
---
# WickTrim: Cuts and Bits from One Byte Budget

### Technical report: planning standard GGUF types, and expert cuts, to an exact file size

**MouseWurX Models** · 28 December 2026 · Code: [WickTrim](https://github.com/MouseWurX/WickTrim) (method, scripts and scores), [Lamplight](https://github.com/MouseWurX/Lamplight) (engine) · Models: [Qwen 4 35B](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF), [Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF), [Cascade 3 30B](https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF) · Video: [WickTrim explained](https://www.youtube.com/watch?v=_x4YjVZVz5Q)

---

## Abstract

WickTrim shrinks a language model to an exact file size and writes an ordinary GGUF file that any llama.cpp engine can run. It estimates how much each planned part of the model matters, and on three of our four large models corrects that estimate by squeezing some parts for real. It picks a standard llama.cpp type for each of those parts within one byte budget, and then searches for a rounding with less error on the inputs each part sees. No expert is cut in any released file.

**Beside GSQ-RCO.** GSQ-RCO files are the ones many people call the best at small sizes, and two groups publish them: ISTA DASLab and Xylolabs. We scored theirs and ours on the same text against the same full models. Drift below is the mean KL divergence from the full model.

- **Qwen 4 35B, 3 bits: about level overall.** With the same word table in every file, ours drifts 23% less on Wikipedia text and 11% less on code than Xylolabs' file with a model part of the same size, and is about level with ISTA DASLab's file that takes the same room on the graphics card. Xylolabs' next file up, 1 GB bigger, ties ours on Wikipedia text and beats it on code, where ours drifts 13% more. At four sizes around it, from 24 to 29 GB, ours drifts 9% to 18% less than ISTA DASLab's files on Wikipedia text and is level with Xylolabs' slightly bigger ones, which are ahead on code.
  Unsloth's files beat ours on code below 19 GB of graphics memory, by 5% to 21%, though they are smaller. On Wikipedia text no file we scored that takes the same room or less drifts less than ours.
- **Glimmer 1.5 30B, 2 and 3 bits: ahead at 10.7 and 11.5 GB, split at 14.1 GB.** On fresh text our 10.7 and 11.5 GB files drift 7% to 8% less than Xylolabs' files of the same size on Wikipedia and 28% to 35% less on code. With about the same room on the graphics card, they drift 26% to 52% less than ISTA DASLab's. Our 14.1 GB file drifts 11% more than Xylolabs' on Wikipedia, 25% less on C code and 17% less on other code.
  Unsloth's files, made by their own method, are the closest rivals. Ours drift 18% less on average at 10.7 GB and 15% less at 11.5 GB, where Wikipedia is about level.
- **Mistral 5 Nano "NemoChonk" 95B, 2 and 3 bits: a win, with smaller files.** On fresh text our 27.3 GB file drifts 4% less than Xylolabs' 28.2 GB one on Wikipedia, 74% less on C code and 67% less on other code. Our 40.0 GB file drifts 13%, 4% and 5% less than their 41.4 GB one. At 50 GB we have no file, and theirs and Unsloth's drift about half to a third as much as our biggest, 46 GB.

**Beside llama.cpp's own files.** Our files drift 29% to 59% less on Qwen 4, for up to 1.4% more bytes, and 31% to 52% less on Glimmer at the same size. The Glimmer lead shrinks on fresh text and against Xylolabs' regular files, which use their own mix of llama.cpp's types: 9% to 29% less at 16.9 GB, and at 15.3 GB 18% more on Wikipedia (section 5.11). Part of the Qwen 4 gain comes from keeping a few small tensors at 8 bits or more, which we learned from ISTA DASLab's file. Stock files given the same change still drift more than ours: ours are 23% to 53% lower, but they write 3% to 11% slower. On Cascade 3 30B, a 14.3 GB file drifts 78% less than the best plain mix we could make at that size.

**Testing every part for real.** Two new studies on small models ask what real tests are worth. On Qwen3-0.6B, plans from real tests drift 49% to 89% less than Unsloth's files of the same size, while plans from a simple calculation, with no tests, drift 14% to 87% less. On the experts of Granite 1B, our plan lost: a plain file with every expert at one type drifted less (section 6.4).

**Open to checking.** The code, the plan behind each released file, the commands and the raw scores are in [one repository](https://github.com/MouseWurX/WickTrim). Anyone can read each step beside the code that does it, rebuild our plans (19 of 21 come out exactly, and the other two differ in one or two parts), score our files, or run the method on another model. One part can't be repeated exactly: some of the text we measured prices on is private.

The method also failed in ways we report in full. Our first Glimmer files drifted 3 to 6 times as much as stock, and an early Cascade file could not answer a basic question. This report covers all 67 studies, with the ties, the losses and the runs that ended without a result. Lower drift has not yet been shown to mean more tasks done, and ISTA DASLab have tested their files on real tasks where we have not.

## Who made this

I am not an engineer and I have no formal training in this field. I worked this out by trial and error, with AI assistants that
wrote much of the code, and I got lucky a few times. Some earlier work we knew and built on, and the Credits name it. Other work we
found only on 28 December 2026, after this report was already public: ProQuant, DartMoQP, Bayesian Bits and Collaborative
Compression. Where our work overlaps with theirs, they published first. If we have missed someone, please tell us and we will add them.

*MouseWurX*

## Key results

![Figure 1. Drift of each full plain-GGUF file as a share of the stock llama.cpp file of the same size. The four Qwen 4 files at the top are 0.4% to 1.4% larger than stock. Below 100% is closer to the full model than stock. Each row compares one model with itself, on wikitext-2. No stock file has the size of the 14 GB Cascade file, so it is compared with the better of two plain mixes. Cascade's WICK-F is left out because nothing was made at its size, and NemoChonk is in section 5.7. Glimmer's IQ3_XXS row is the file we replaced on 23 December (section 5.10).](https://mousewurx-wicktrim-paper.static.hf.space/graphs/report-summary.svg)

- **Against GSQ-RCO files: about level on Qwen 4 with one loss on code, mixed on Glimmer.** Our released 3-bit Qwen 4 file drifts 6% less than ISTA DASLab's on wikitext and 5% more on code, and it is
  the smaller download, 26.1 GB against 37.3 GB. At their
  size, our plan without rounding was behind theirs on both. Beside Xylolabs' Qwen 4 files, ours beats the one with a model part of the same size (14.5 GB) by 23% on wikitext and
  11% on code. The next one up, 1 GB bigger, is level on wikitext and beats ours on code (ours drifts 13% more). At 4 bits, our IQ4_XS size file is about level with ISTA DASLab's Q4_K_S, with a model part 1.4 GB smaller. Below 19 GB, smaller Unsloth files beat ours on code and lose on wikitext (section 5.12). On Glimmer, on fresh text, ours
  beat both makers' files at 10.7 and 11.5 GB on all three texts, by 7% to 8% over Xylolabs on Wikipedia and 28% to 35% on code. At 14.1 GB Xylolabs' file is ahead on Wikipedia and ours on code. Unsloth's files are the closest rivals at the two smaller sizes: ours drift 19% to 22% less on code, and 11.5 GB is about level on Wikipedia (section 5.14).
- **Five sizes of NemoChonk 95B, 27 to 46 GB.** On fresh text the 27.3 GB file beats Xylolabs' 28.2 GB GSQ-RCO file and the 40.0 GB file beats their 41.4 GB one, on all three texts. The leads are large on code at
  2 bits and small on code at 3 bits (section 5.9). Both rivals' 50 GB files are far closer than our biggest (section 5.11).
- **Better at four sizes on Qwen 4 35B.** From 3 to 5 bits, our files drift 29% to 59% less than stock, for up to 1.4% more bytes
  (section 5.1). They write at 96% to 106% of stock's speed.
- **Four more Qwen 4 sizes, 24 to 29 GB.** They drift 49% to 62% less than llama.cpp's files with the same joining matrices. Two of them write slower, at 94.7% and 92.3% of stock's
  speed (section 5.1).
- **Better at four sizes on Glimmer 1.5 30B.** 35%, 31%, 52% and 37% less drift than stock IQ3_XXS, IQ4_XS, Q4_K_M and Q5_K_M, at 99% to 104% of
  stock's speed (section 5.2). The first IQ4_XS file was too slow to release, so that size was planned again. The IQ3_XXS size has since been remade three times (sections 5.10, 5.13 and 5.14).
  Those scores are on a test the plan had partly seen. On fresh text the two bigger files keep their lead, and the IQ4_XS one loses to Xylolabs' regular IQ4_XS on Wikipedia (section 5.11).
- **A working 14.3 GB Cascade 3.** Learned rounding made 2-bit experts usable. The file drifts 78% less than a plain mix of
  the same size (section 5.3).
- **Rounded files can be mixed.** Taking some experts from each of three finished Cascade files made new ones of 15.2, 16.0 and 17.0 GB with no new rounding. The last two
  drift 22% to 38% less than the public files we found at their sizes. All three are released, for people who can't fit the 18 GB file (section 5.3).
- **Small tensors can matter a lot.** Keeping Qwen 4's joining matrices at 8 bits or more adds 0.15 to 0.27 GB. It took 10% to 32% off our files'
  drift and 8% to 11% off the stock files' (section 5.1).
- **The plan and the rounding both help.** On wikitext the plan alone was worth 17% to 35% on Qwen 4 and 19% to 37% on Glimmer (5% in the file
  planned for speed). Our learned rounding then took off another 6% to 12%, and 15% to 27%. On code it added 8% or less on both, often within the error. On Cascade the rounding did the work, on
  code too.
- **Rounding alone helps, up to a point.** With every type left as stock has it, our rounding took 30% off the drift of an 18 GB Cascade file and 9% off
  an 18.9 GB one. At 22.6 GB it took off 2% on wikitext, within the error, and 9% on code (section 5.3).
- **The type can matter more than the rounding.** On Cascade, plain IQ4_NL experts beat our rounded 18 GB file by 23% on wikitext and 33% on code, for
  0.9 GB more (section 5.3).
- **The cost estimate can be badly wrong.** On Glimmer it was off by up to 702 times between layers. Squeezing a few
  single layers for real catches this, and correcting the estimate with those layers fixed the plan (section 5.2).
- **The program's first run with every part tested for real.** On Qwen3-0.6B, at 346 MB, the finished file drifts 39% less than llama.cpp's own planner on Wikipedia and 42% less on code, and 78% and 81% less
  than Unsloth's file of that size (section 5.5). It is a very small model, so expect less on a large one.
- **Real tests beat a simple calculation on Qwen3-0.6B.** Against testing every part at every type, one real test of most parts costs 1.9% more drift. A simple
  calculation with no tests costs 28.9% more. Our own formula was not part of that comparison (section 6.4).
- **A plan can lose to a plain file.** On Granite 1B's expert matrices, our fullest plan drifted 2.8% more than a file with every expert matrix at the same type, at the same
  size. None of the ways of planning we tried clearly beat it (section 6.4).
- **Keep the experts.** On Qwen3.6 35B, keeping all 256 experts at 2 bits beat keeping half of them at 4 bits, 0.181
  against 0.511, at about the same bytes (section 7.1).

## In plain words

A model file is a big box of numbers. To make it smaller, each number is stored with less detail. The usual recipe treats
every part of the model in much the same way. WickTrim first estimates which parts the model's answers lean on, tests some of them for real on most models, then gives
those parts more detail and the others less, until the file is exactly the size you asked for. It works like a
household budget: one spreadsheet, one currency, and the money goes where it matters. Cancelling something altogether is
just its cheapest plan. The name comes from "trimming the wick lets it burn brighter with less".

## 1. Introduction

We want one local model that does real work on one consumer PC: a 16 GB graphics card and 32 GB of RAM. For models of 30
to 35 billion weights that means about 2 to 4 bits a weight, where the way the bits are spread matters a lot. Four
findings shaped the method:

1. **Parts are not equal.** Giving each tensor its own type at a fixed file size made Qwen3-4B 38% closer to the full model at
   Q4_K_M's size (section 5.4). NariQ reports the same idea for its own format.
2. **The plan matters more than the format.** With the same trellis codes and the same bytes, our plan drifted a third as
   much as our rebuild of NariQ's (section 8.3).
3. **Experts are most of the bytes.** In Qwen 4 35B the routed experts hold 57% of the weights. Cutting experts and
   lowering bits are normally done one after the other, so neither step knows what the other will do.
4. **A file few people can run helps few people.** Our early files used trellis codes that only our engine reads. Since 21
   December, WickTrim writes only standard types.

**Contributions.**

- **One budget for cuts and types** (section 3.1): an expert cut is the 0-bit rung of the same price ladder. The ideas behind this
  were already out there. The exact budget follows NariQ and GSQ-RCO, which we knew before we started. We wrote our version on 29
  November 2026, independently of Bayesian Bits, ProQuant, DartMoQP and Collaborative Compression, whose work we learned of on 28
  December 2026 (section 2). Its cuts are still untested in a finished file.
- **The Masked Job Fisher, MJF** (section 3.3): a two-sided sensitivity estimate, read on job chats and Wikipedia text. In the job chats
  it skips the words the model only reads.
- **A check and a correction for the estimate** (section 3.5): some parts are squeezed for real, and their scores correct the estimate. It came after
  Qwen 4's first plans, and Qwen 4 never had it.
- **Learned rounding inside standard types** (section 3.7): a direct search over the codes each type allows, using forward
  passes only.
- **A full record** (section 4.5): every study, with ties, losses and stopped runs.

## 2. Related work

**Rounding.** GPTQ corrects each column's rounding error in the columns that follow. YAQA adds the output side, so errors
count by their effect on the model's final odds. GSQ learns the codes by gradient. QuIP, QuIP# and QTIP use rotations
and trellis codes to store more in the same bits.

**Mixed types.** llama.cpp's stock recipes give some tensors a higher type by fixed rules, helped by an importance matrix.
Recent llama.cpp versions also have a planner that aims for a target size. NariQ sets a width per tensor under a byte
budget. RCO picks types under an exact budget.

**Expert cuts.** REAP removes experts by how much the router uses them. HOPE also counts how experts work together, and
includes REAP as a special case.

**Cuts and bits as one choice.** The ideas behind this were already out there. The budget comes from work we knew and followed. NariQ
sets a width per tensor under a byte budget, and RCO, the planner in GSQ-RCO, keeps to an exact one. We knew RCO by 26 November 2026.
An appendix of its paper also lets each expert be pruned or given 2 to 5 bits, with the share to prune set beforehand. Our notes from
that week don't mention that appendix, but we had the paper, so we don't claim to have reached this without RCO.

We wrote our version, where the planner also picks how many experts to cut, on 29 November 2026. We did that independently of the next
four, whose work we learned of on 28 December 2026. Bayesian Bits (2020) made 0 bits, which removes a part, a choice beside the other
bit sizes. ProQuant (October 2026) does it for whole experts: each gets 0, 2 or 3 bits from one average bit budget for the model.
DartMoQP (paper December 2026, 0-bit code since May 2026) does it for slices inside each expert, with the same budget for every layer.
Collaborative Compression (2025) cuts experts first, then spends a memory budget on standard llama.cpp types, and released its files as
GGUF. All of them tested their cuts, while ours is still a design. We have not run any of these methods on cuts, so we make no claim to
be better.

| | WickTrim | NariQ | GSQ-RCO | REAP | llama.cpp stock |
|---|---|---|---|---|---|
| Picks a type per | tensor | tensor | layer | none | tensor, fixed recipe |
| Budget | exact bytes | exact bytes | target bits | expert count | none |
| Score | Masked Job Fisher | masked loss | its own score | router use | importance matrix |
| Can remove experts | yes, as 0 bits (not in a released file yet) | no | RCO can, in its paper | yes | no |
| Rounding | llama.cpp's, then ours if it helps | YAQA on trellis | learned (GSQ) | none | importance matrix |
| Format | standard GGUF | its own trellis types | standard GGUF | any | standard GGUF |
| Runs in stock llama.cpp | yes | no | yes | yes | yes |

This table compares designs, not results. Section 5.6 measures WickTrim against a GSQ-RCO file of the same model. NariQ
publishes packed files and an engine, but not its quantizer, so the NARIQ rows in section 8.3 are our reading of its
paper. The claims in the other papers are unproven in our lab, as we have yet to test, unless a section below says otherwise.

## 3. Method

### 3.1 The problem

Each planned tensor `i` can take one type `t` from a ladder. Each rung has a size in bytes and a price in drift. The plan
is the set of types that solves:

    minimise    sum over i of  drift(i, t_i)
    subject to  sum over i of  bytes(i, t_i)  <=  B

`B` is the byte count of the stock file we compare with. On a mixture of experts, the lowest rung is 0 bits: the expert is
cut, and its drift is the price of replacing its weights with zero. Cuts and types are then the same kind of choice, as in the
earlier work named in section 2.

### 3.2 Calibration text

The text should look like the model's real work, so the model writes it:

1. The full model is loaded at Q8_0, which is nearly lossless.
2. It does a set of tuning jobs: agent chats (mail, office, code repositories, tool calls, web lookups, Blender), 21 kinds
   of practice jobs from code to medicine and Lean proofs, and 60 terminal tasks with permissive licences. NemoChonk's run used
   a smaller set: 16 terminal tasks and 9 agent chats from the mail, office and code sets.
3. Its own replies become the calibration text, mixed about half and half with plain wikitext.

The held-out jobs and the blind test split are never used here.

### 3.3 The price: Masked Job Fisher

A linear layer computes `y = W x`. Rounding adds an error `D` to `W`. How much that hurts depends on two things: which
inputs are loud, `H_in = E[x x^T]`, and which outputs the final answer is sensitive to, `H_out = E[g g^T]`, where `g` is the
gradient of the model's own KL divergence at the layer's output. With `n` the number of rows that pass through the
tensor, the price of an error is:

    drift(D)  =  1/2 * n * trace( H_out * D * H_in * D^T ) / words

The two-sided form is YAQA's. On a mixing desk, `H_in` says which microphones are live and `H_out` says which speakers
people are listening to. Noise matters only where a live microphone feeds a speaker someone hears.

The **Masked Job Fisher** is this estimate with some words left out. The output side skips words the model only reads in job chats. About half of the
text is WikiText-2, counted in full, so most of the counted words are Wikipedia text, not job replies. The input side counts every word. For NemoChonk we
kept only the diagonal of `H_out`, because the full matrices were too big.

- **Template mask.** System prompts, user messages, tool results and chat markers get weight 0. The model never has to
  predict them. NariQ does the same.
- **Grammar mask.** When the model calls a tool, the engine's grammar writes the JSON frame, the names of required
  arguments and any part of a name that is already settled. Those get weight 0 too. The real choices keep weight 1.
- **Jobs.** Job replies are part of the count, so a part that matters for jobs weighs more. They are the smaller part of it.

In the job chats, it is like marking a test on the answers a student wrote, not on the printed form around them.

**Experts.** Each expert gets its own `H_in` and `H_out`, from only the words sent to it. Experts seen on fewer than 128 words
use the average of the layer instead. We also record how much each kind of
job leans on each expert, for later plans aimed at one kind of work.

### 3.4 The ladder

llama-quantize writes the model once per candidate type, with an importance matrix from the same text. Each tensor's real
size and real rounding error are read from those files, so the prices use real files. Most released files then get our
rounding, which changes the error, and Qwen 4's prices come from its Uncensored version.

The K types, IQ2, IQ3 and IQ4_XS need rows that divide by 256. Qwen 4 and Glimmer fit, and use IQ2_XXS, IQ2_S, IQ3_XXS,
IQ3_S, IQ4_XS, Q5_K, Q6_K and Q8_0. Cascade 3's experts are 2,688 by 1,856, so only Q2_0, MXFP4, IQ4_NL, Q5_0 and Q8_0
fit them. The token table and the output head are not planned: they keep the stock file's types, or Q8_0 on Cascade.
Qwen 4's joining matrices are not planned either: the released files keep them at Q8_0 or BF16 (section 5.1). The packaged program has begun to plan
the token table and the output head (section 5.5).

### 3.5 Checking and correcting the price

The estimate looks at each layer alone, so it can rank layers wrongly. Squeezing single layers for real, one at a time, and measuring the added KL
divergence shows where. If the ratio of measured to estimated cost varies by more than 8 times between layers, no plan is made from the raw prices.

This check was added after Glimmer's first plan failed. Qwen 4's files were planned before it existed and never had it. Cascade had all 23 expert layers
squeezed, NemoChonk 8 of 28, and Glimmer 6 of 52 layers, with 12 groups of parts added for its three smallest files. No released file comes from a run
that squeezed every part for real. The program's next version does that (section 5.5), and section 6.4 shows what it is worth on a small model.

The prices can then be put on the measured scale. Each measured layer gets one factor, measured cost over estimated cost.
Layers in between get a value between their neighbours' on a log scale. The order of tensors and types inside a layer is kept.

### 3.6 The planner

1. Each ladder is cleaned: a rung that costs more and drifts more than another is dropped, and the rest is reduced to its
   lower convex hull.
2. Every tensor starts on its smallest rung. Upgrades are bought in order of drift saved per byte.
3. Leftover bytes go to single upgrades that still fit, then to swaps (one tensor down, another up) while the total falls.

The plan never goes over budget. The exact-budget pick follows RCO, with our price in place of its own.

**Limits set by the file format.** A GGUF tensor has one type, so all experts in a layer's tensor share it. Stock llama.cpp
reads one expert count for the whole model, so every layer must keep the same number of experts. For cuts, the planner
tries several kept shares, and each layer drops its cheapest experts. The price of a cut is pessimistic, because the
router sends the words to another expert and the formula gives no credit for that. All released files keep every expert.

### 3.7 Learned rounding

llama.cpp rounds each block mostly on its own. A second pass, `iq_round.py`, can re-round the finished file. For each
tensor it searches the codes, signs and scales its type allows, one block at a time, and keeps a change only if it lowers:

    trace( D * H_in * D^T )

Types, bytes and format stay the same. It needs only forward passes. The goal is the one GSQ uses; the search is our own
coordinate descent, so this is not GSQ. Experts seen on fewer than 128 words keep llama.cpp's rounding, because there is
too little to learn from. The rounding reads WikiText-2's training part and our own source code. NemoChonk's also reads the price text, and Glimmer's newest
files also read code in 14 languages. It is not weighted by jobs. Files made this way carry an R in the name.

### 3.8 The file

llama-quantize writes the file from the list of types. The result is a plain GGUF for llama.cpp, LM Studio, Ollama or our own engine,
Lamplight. No engine changes are needed. Each file name carries a standard type, such as IQ3_XXS, so tools recognise it.

## 4. Experimental setup

### 4.1 Models

| Model | Kind | Used for |
|---|---|---|
| Qwen 4 35B-A3B | mixture of experts | main result, eight sizes; GSQ-RCO; n-gram table |
| Qwen 4 35B-A3B Uncensored | mixture of experts | main result, 3 and 4 bits |
| Muse Glimmer 1.5 30B | dense | main result, four sizes |
| Nemotron-Labs Cascade 3 30B-A3B | mixture of experts | main result, nine sizes |
| NemoChonk Nano 95B-A7B Preview | mixture of experts | main result, five sizes |
| Qwen3.6 35B-A3B | mixture of experts | keep, cut or fold experts |
| Inkling 2 Mini | mixture of experts | expert cuts, estimates only |
| Qwen3-4B, Qwen3.5 4B Heretic | dense | planner, trellis, heal, forward tune |
| Qwen3-0.6B | dense | rounding, first three runs of the program |
| A 60% expert cut of Qwen3.8-Flash-Next | mixture of experts | early mixed-type studies |

### 4.2 Metrics

- **KLD (drift).** Mean KL divergence between the full model's next-word odds and the squeezed model's. 0 means identical.
  Unless a table says otherwise, the reference is the full BF16 model and the text is the wikitext-2 test set. Full runs
  use 32 pieces of 2,048 tokens. NemoChonk's runs use 16, and its reference keeps the experts in MXFP4, as Mistral ships them. A ± is the margin llama-perplexity reports.
- **Code KLD.** The same measure on source code.
- **Answers KLD.** The same measure, counted only on the model's own turns in tool-work chats.
- **Same top word.** How often both models pick the same next word.
- **Speed.** Tokens a second from llama-bench.

Mean and median KLD differ a lot, because a few words carry most of the drift. We compare means with means only.

### 4.3 A fair comparison

Where llama.cpp has a file of the same size, we compare with it, made with an importance matrix, on the
same text, against the same reference. Where it has none, the section says what we used instead. Another method appears in a table or graph only where we measured it on the
same model, text and reference. Numbers from different tables should not be compared.

**How much text is enough?** We ranked 24 files of Qwen3.5 4B on 4 pieces of text and again on 32. The
ranking barely changed (rank correlation 0.998), though the short test read about 15% low. Short tests are therefore used
only to rank candidates against each other, never as results.

### 4.4 Release gates

These are our targets. Files released with a miss are listed below. The speed bar was 97% until 23 December and is 90% since.

1. It drifts less than the stock file of the same size, by more than both margins of error together.
2. It is no worse on the model's own answers or on code, whichever the run measured.
3. It writes at 90% of the stock file's speed or better (97% until 23 December). The misses listed below are against 97%.
4. It answers basic questions correctly, such as naming the capital of France, and matches the full model's top word at least 80% of the time.

Cascade's 22.6 GB file misses gate 1: it ties stock on wikitext. It was released, with that on its page, because it drifts 9% less on code and is the closest
of our Cascade files to the full model. No stock file has the size of Cascade's 15.2, 16.0 and 17.0 GB files. We judged gate 1 against public files of 16 and 17 GB, and against our own 14.31 GB file for the 15.2 GB one. Gate 4 was added after Cascade's WICK-F. Cascade's 18.9 GB file was released before it was asked the questions of gate 4, and passed them the same night. Qwen 4's WICK-4 misses gate 3 and was released as a marked
exception. The first version of the three larger files in section 5.1 missed it too, at 94.0% to 96.6%. Of the files that replaced them, only the Q5_K_M one does, at 96.3%. Qwen 4's 25.09 and 29.40 GB files miss it at 94.7% and 92.3%, and were released with that on their page. Glimmer's first IQ4_XS file missed it by more and was held back. "Better at
real jobs" is a separate claim. It needs a win of more than 5 jobs a round over three rounds of held-out jobs, and no file
has been through that test yet.

### 4.5 Every study at a glance

**Better**, **worse** and **tie** compare with the stock file of the same size, unless the row says otherwise. **Broken** means the
file fails a basic question. **No gain** means the step changed nothing we could measure. **Failed on speed** means it drifted less
but wrote too slowly to release. **Estimate only** means nothing was
measured on text.

| # | Study | Model | Outcome | Section |
|---|---|---|---|---|
| 1 | Our plan at 3 bits (WICK-3) | Qwen 4 35B Uncensored | **better**: 33% less drift | 5.1 |
| 2 | Our plan at 4 bits (WICK-4) | Qwen 4 35B Uncensored | **better**: 31% less drift, but 1% to 8% slower | 5.1 |
| 3 | Learned rounding on WICK-3 (WICK-3-R) | Qwen 4 35B Uncensored | **better**: 39% less drift than stock | 5.1 |
| 4 | First plan, 3 and 4 bits | Glimmer 1.5 30B | **worse**: 3.3 and 5.7 times stock's drift | 5.2 |
| 5 | Corrected plan at 3 bits | Glimmer 1.5 30B | **better**: 24% less drift | 5.2 |
| 6 | Learned rounding on the corrected plan | Glimmer 1.5 30B | **better**: 35% less drift than stock | 5.2 |
| 7 | Our plan at 18 GB (WICK-M) | Cascade 3 30B | **tie** | 5.3 |
| 8 | A 12 GB file (WICK-F) | Cascade 3 30B | **broken**: file removed | 5.3 |
| 9 | Types by part | Qwen3-4B | **better**: 38% and 47% less drift; no gain on jobs | 5.4 |
| 10 | Types by word on the output head | Qwen3-4B | **no gain** over types by part | 5.4 |
| 11 | First file from the packaged program | Qwen3-0.6B | **broken**, though closest of three | 5.5 |
| 12 | Real cost of single layers | Glimmer 1.5 30B | the estimate was wrong by up to 702 times | 5.2 |
| 13 | Learned rounding, one type at a time | Qwen3-0.6B | **better** on all eight types | 6.1 |
| 14 | Damping for the rounding | Qwen3-0.6B | 0.3 is best on new text | 6.1 |
| 15 | Forward tune | Qwen3.5 4B | **better**, by 4% | 6.2 |
| 16 | Forward tune | Qwen 4 35B Uncensored | **no gain** | 6.2 |
| 17 | Two-layer trials of the plain planner | Qwen 4, Glimmer | **tie** | 6.3 |
| 18 | Keep, cut or fold experts | Qwen3.6 35B | cutting and folding **worse** than fewer bits | 7.1 |
| 19 | Cuts and bits on one budget | Inkling 2 Mini | **estimate only** | 7.2 |
| 20 | Mixed types and better rounding | 60% cut of Flash-Next | **better** | 8.1 |
| 21 | An additive type picker | 60% cut of Flash-Next | **worse** than our hand-made mix | 8.1 |
| 22 | Trellis rounding | Qwen3-0.6B | **better**, but only our engine reads it | 8.2 |
| 23 | Trellis codes with our plan | Qwen3.5 4B | **better**: 40% less mean drift | 8.3 |
| 24 | Healing after the squeeze | Qwen3.5 4B, Qwen3-4B | **better** on tool text; jobs within noise | 8.4 |
| 25 | Format by sensitivity (I/K rule) | Qwen3.5 4B | **worse** | 8.5 |
| 26 | Two-layer trial of trellis codes | Qwen 4 35B Uncensored | **tie** | 8.6 |
| 27 | Dropping rows of the n-gram table | Qwen 4 35B | **worse** at every level tried | 8.7 |
| 28 | Fewer bits in the n-gram table | Qwen 4 35B | a trade: 5.1 GB saved for 0.054 KLD | 8.7 |
| 29 | Our plan and learned rounding at 14 GB (WICK-14GB-R) | Cascade 3 30B | **better**: 78% less drift than a plain mix of the same size | 5.3 |
| 30 | Our plan and learned rounding at IQ3_XXS, IQ4_XS, Q4_K_M and Q5_K_M sizes | Qwen 4 35B | **better**: 40%, 36%, 41% and 22% less drift; the last three write 3% to 6% slower. Replaced by study 37 | 5.1 |
| 31 | Our plan, without rounding, at the size of a GSQ-RCO file | Qwen 4 35B | **worse** than GSQ-RCO: 19% more drift | 5.6 |
| 32 | A GSQ-RCO file with our choices for the parts we don't plan | Qwen 4 35B | its drift rose from 0.116 to 0.165, about level with the first version of our file | 5.6 |
| 33 | Corrected plan and learned rounding at Q4_K_M and Q5_K_M sizes | Glimmer 1.5 30B | **better**: 52% and 37% less drift, slightly faster | 5.2 |
| 34 | Corrected plan and learned rounding at IQ4_XS size | Glimmer 1.5 30B | **failed on speed**: 37% less drift, but 89% of stock's speed; not released | 5.2 |
| 35 | Swapping a GSQ-RCO file's unplanned parts into our 3-bit file, one group at a time | Qwen 4 35B | the joining matrices explain the gap: 0.161 to 0.109 | 5.6 |
| 36 | Fewer bits for the n-gram rows read least | Qwen 4 35B | a small cost in drift, but needs our engine | 8.7 |
| 37 | Joining matrices at 8 bits or more in our four files | Qwen 4 35B | **better**: 59%, 51%, 56% and 29% less drift than stock, for 0.4% to 1.4% more bytes | 5.1 |
| 38 | The same joining matrices in the stock files | Qwen 4 35B | stock gains too: 8% to 11% less drift | 5.1 |
| 39 | Learned rounding with MXFP4 experts, 18 GB (WICK-18GB-R) | Cascade 3 30B | **better**: 30% less drift | 5.3 |
| 40 | Learned rounding with Q5_0 experts, 22.6 GB (WICK-23GB-R) | Cascade 3 30B | **tie** on wikitext, 9% less drift on code; released | 5.3 |
| 43 | IQ4_NL experts at 18.9 GB, plain and with learned rounding (WICK-19GB-R) | Cascade 3 30B | **better**: rounding takes off 9%. But plain IQ4_NL beats our 18 GB file | 5.3 |
| 44 | Our 3-bit file beside public GSQ-RCO files | Glimmer 1.5 30B | **better** than ISTA DASLab's (8% less drift), **worse** than Xylolabs' (6% more) | 5.6 |
| 45 | Our 3- and 4-bit files beside seven public GSQ-RCO files | Qwen 4 35B | **better** than both makers' files with the same size of model part, **about level** with ISTA DASLab's at 3 and 4 bits, **worse** on code than Xylolabs' next size up (13% more) | 5.6 |
| 46 | Three in-between sizes, 15.2 to 17.0 GB, mixed from our rounded files | Cascade 3 30B | **better**: 22% to 38% less drift than public files of 16 and 17 GB; released | 5.3 |
| 63 | The plans of study 61 with our learned rounding, then stretched half-way back to length | Glimmer 1.5 30B | **better**: 11% and 12% less drift on average at 11.5 and 10.7 GB, all of it on code; Wikipedia level. **Worse** on Wikipedia without the stretch. Both released | 5.14 |
| 62 | Stretching the rows of 18 finished files back to full length | Glimmer 1.5 30B, NemoChonk 95B, Qwen 4 35B, Cascade 3 30B | **mixed**: 12% less drift on one old Glimmer file and 1% on three NemoChonk files; 4% to 37% **worse** on four Qwen 4 and four Cascade files; no change on six. None released | 5.14 |
| 61 | New plans, a bigger importance matrix and ordinary rounding | Glimmer 1.5 30B | **better** than Unsloth's and Xylolabs' files on average at 10.7 and 11.5 GB; at 14.1 GB no better than the file we had. All three sizes released | 5.13 |
| 60 | Our eight files beside every other maker's, Unsloth's included | Qwen 4 35B | **mixed**: **better** on wikitext than any file with the same room on the card or less; **worse** on code than smaller Unsloth files at our five smallest sizes (5% to 26% more drift) | 5.12 |
| 59 | Rounding the 11.5 GB file again with more varied text | Glimmer 1.5 30B | **no gain**: after a quarter of the layers, level with the old rounding on Wikipedia; stopped there | 5.10 |
| 58 | Where the Wikipedia loss comes from | Glimmer 1.5 30B | the rounding, not the plan: our whole-model rounding added 19% on fresh Wikipedia text, and Xylolabs' took off 11% | 5.10 |
| 57 | Our nine files beside every other maker's, on fresh text | Glimmer 1.5 30B, NemoChonk 95B | **mixed**. Glimmer **better** at 16.9 and 19.8 GB, **worse** on Wikipedia at 11.5 and 15.3 GB. NemoChonk **better** up to 40 GB, close to a tie at 46 GB; rivals' 50 GB files are far closer | 5.11 |
| 56 | Forward tune on the remade 11.5 GB file | Glimmer 1.5 30B | **better**: 11% less drift on fresh Wikipedia text, 2% and 4% on code; released | 5.10, 6.2 |
| 55 | New plan and rounding at 11.5, 12.4 and 14.1 GB | Glimmer 1.5 30B | **worse** than Xylolabs' files on Wikipedia (11% to 33% more drift), **better** on C code (21% to 25% less) | 5.10 |
| 54 | Real cost of attention and feed-forward parts | Glimmer 1.5 30B | the prices were wrong inside layers too; a new plan drifts 14% less before rounding | 5.10 |
| 53 | Three bigger sizes, 34.0, 40.0 and 45.9 GB | NemoChonk 95B | **better** at 40 GB than Xylolabs' and Unsloth's 41.4 GB files (4% to 37% less drift); released | 5.9 |
| 52 | Smaller types outside the experts, 27.3 GB | NemoChonk 95B | **better** than Xylolabs' 28.2 GB file (4% less drift on Wikipedia, 74% and 67% on code); released | 5.9 |
| 51 | The program reads code too, and checks its plan before rounding | Qwen3-0.6B | **better** than llama.cpp's planner (42% less drift, 46% on code), but **failed on speed** at 80% to 84% | 5.5 |
| 50 | Four in-between sizes, 24.1 to 29.4 GB, plan and learned rounding | Qwen 4 35B | **better** than stock at all four (49% to 62% less drift), and than ISTA DASLab's on wikitext; **worse** on code than Xylolabs' slightly bigger files (10% to 15% more). Released, two of them as speed exceptions | 5.1, 5.6 |
| 49 | Two of our files and nine rival files on fresh text | Glimmer 1.5 30B, NemoChonk 95B | NemoChonk **better** than both rivals' 2-bit files. Glimmer **worse** than Xylolabs' (9% to 18% more), **better** than ISTA DASLab's | 5.8 |
| 47 | The same kind of mix at 18 GB | Cascade 3 30B | **no gain**: 6% more drift than WICK-18GB-R, level on code | 5.3 |
| 48 | Plan and learned rounding at 2 bits, 29.8 GB (WICK-2-R) | NemoChonk 95B | **better** than Xylolabs' smaller GSQ-RCO file on code (66% less drift), 12% less on wikitext; released | 5.7 |
| 64 | The program tests every part at every type, then plans, checks and rounds | Qwen3-0.6B | **better**: 39% and 42% less drift than llama.cpp's planner, 78% and 81% less than Unsloth's Q3_K_M. Just under 90% of the fastest rival's speed | 5.5 |
| 65 | Prices from real tests against a simple calculation, six sizes | Qwen3-0.6B | **better**: one test a part drifts 21% less than a simple calculation, and 74% less than Unsloth's files | 6.4 |
| 66 | Planned expert types against one type for every expert | Granite 1B | **worse**: 2.8% more drift than the plain file at the two sizes where there is one | 6.4 |
| 67 | Prices read from a model that is already squeezed, and corrections learned from whole files | Qwen3-0.6B, Granite 1B | **mixed**: no gain on Qwen3-0.6B; on Granite 3.8% less drift at 2 to 2.5 bits and 2.1% more at 3 to 3.6 | 6.4 |
| 41 | The program plans the output head and token table too | Qwen3-0.6B | **better**: 72% less drift, in a quick run | 5.5 |
| 42 | A faster plan and learned rounding at IQ4_XS size | Glimmer 1.5 30B | **better**: 31% less drift, at 99% of stock's speed | 5.2 |

## 5. Main results: plain GGUF files

### 5.1 Qwen 4 35B-A3B: better at every size tried

**The released files: Qwen's own weights, four sizes (22 December).** These use our plan, our rounding, and joining matrices kept at 8 bits or more. The joining
matrices are small tensors that every layer's output passes through. llama-quantize squeezes them to the file's main type, and the first version of our files did the same.
Now the `hc_*` ones are Q8_0, and `ple_key`, `ple_value`, `ssm_beta_alpha` and `output_hc_*` are BF16. We took these types from ISTA DASLab's file (section 5.6). Nothing was
planned or rounded again. The Q4_K_M file also keeps its token table at Q8_0. We gave the stock files the same joining matrices, to see how much of the gain is ours.

![Figure 2. Qwen 4 35B, Qwen's own weights, on wikitext-2. The WickTrim files are the released ones, 0.4% to 1.4% larger than stock. The middle line is the stock file with the same joining matrices as ours.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen4-wikitext.svg)

| File | Size | Wiki KLD | Same top word | Code KLD | Speed, share of stock |
|---|---|---|---|---|---|
| **WICK-3-R, IQ3_XXS** | 26.09 GB | **0.1097 ± 0.0015** | **86.9%** | **0.1342 ± 0.0027** | 97 t/s, 106% |
| first version | 25.82 GB | 0.1609 ± 0.0020 | 83.7% | 0.1890 ± 0.0036 | 91 t/s, 99% |
| stock, same joining matrices | 26.09 GB | 0.2354 ± 0.0026 | 80.8% | 0.2349 ± 0.0041 | 102 t/s, 111% |
| stock IQ3_XXS | 25.82 GB | 0.2658 ± 0.0027 | 79.3% | 0.2653 ± 0.0045 | 92 t/s |
| **WICK-4-R, IQ4_XS** | 31.07 GB | **0.0475 ± 0.0008** | **91.3%** | **0.0584 ± 0.0014** | 100 t/s, 98% |
| first version | 30.85 GB | 0.0620 ± 0.0010 | 89.8% | 0.0908 ± 0.0020 | 97 t/s, 96% |
| stock, same joining matrices | 31.07 GB | 0.0871 ± 0.0012 | 87.9% | 0.0881 ± 0.0018 | 107 t/s, 105% |
| stock IQ4_XS | 30.85 GB | 0.0978 ± 0.0013 | 87.4% | 0.1084 ± 0.0023 | 102 t/s |
| **WICK-4-R, Q4_K_M** (token table at Q8_0 too) | 33.74 GB | **0.0362 ± 0.0006** | **92.1%** | **0.0436 ± 0.0010** | 110 t/s, 104% |
| joining matrices only | 33.48 GB | 0.0374 ± 0.0006 | **92.1%** | 0.0447 ± 0.0011 | 100 t/s, 94% |
| first version | 33.29 GB | 0.0483 ± 0.0007 | 91.2% | 0.0630 ± 0.0014 | 95 t/s, 90% |
| stock, same joining matrices | 33.48 GB | 0.0753 ± 0.0011 | 88.9% | 0.0778 ± 0.0017 | 113 t/s, 107% |
| stock Q4_K_M | 33.29 GB | 0.0822 ± 0.0011 | 88.3% | 0.0929 ± 0.0019 | 106 t/s |
| **WICK-5-R, Q5_K_M** | 36.97 GB | **0.0313 ± 0.0006** | **92.9%** | **0.0364 ± 0.0009** | 99 t/s, 96% |
| first version | 36.81 GB | 0.0350 ± 0.0005 | 92.4% | 0.0425 ± 0.0010 | 98 t/s, 95% |
| stock, same joining matrices | 36.97 GB | 0.0407 ± 0.0006 | 91.4% | 0.0456 ± 0.0011 | 110 t/s, 107% |
| stock Q5_K_M | 36.81 GB | 0.0442 ± 0.0006 | 91.4% | 0.0508 ± 0.0012 | 103 t/s |

- **Less drift than stock at every size**: 59%, 51%, 56% and 29% on wikitext, and 49%, 46%, 53% and 28% on code. The files are 1.1%, 0.7%, 1.4% and 0.4% larger.
- **Against stock with the same joining matrices, the lead is smaller but holds**: 53%, 45%, 52% and 23% on wikitext, and 43%, 34%, 44% and 20% on code. The sizes match
  exactly, except that our Q4_K_M file is 0.25 GB larger because of its token table. Anyone can make this change to a stock file with llama-quantize's `--tensor-type`.
- **The change helped our files more than stock's.** It took 32%, 23%, 23% and 10% off our wikitext drift, and 11%, 11%, 8% and 8% off stock's.
- **The 8-bit token table adds little**: 3% on wikitext and 2% on code, about the size of the error.
- **Read the speeds loosely.** They come from one NVIDIA A100, where the same file varied by up to about 5% between runs. Our files write at 96% to 106% of plain stock's speed, but
  stock with the same joining matrices is faster still. Only the Q5_K_M file is under our 97% gate.

**Four sizes in between (23 December).** These have the same method and the same fixed joining matrices as the files above. We gave the planned tensors the bytes that ISTA DASLab's files
of those sizes give them. They share many tensors with the 3- and 4-bit files. The stock files have the same joining matrices too.

![Figure 3. Qwen 4 35B, our eight sizes on wikitext-2, each beside llama.cpp's file of about the same size with the same joining matrices.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen4-sizes-all.svg)

| File | Size | Wiki KLD | Same top word | Code KLD | Speed, share of stock |
|---|---|---|---|---|---|
| **WICK-24GB-R, IQ2_M** | 24.08 GB | **0.1833 ± 0.0023** | **83.3%** | **0.2051 ± 0.0039** | 100% |
| stock IQ2_M | 24.11 GB | 0.3745 ± 0.0035 | 75.3% | 0.3247 ± 0.0052 | |
| **WICK-25GB-R, Q2_K** | 25.09 GB | **0.1402 ± 0.0019** | **85.6%** | **0.1743 ± 0.0035** | 94.7% |
| stock Q2_K | 25.41 GB | 0.3649 ± 0.0037 | 76.4% | 0.3333 ± 0.0057 | |
| **WICK-27GB-R, IQ3_S** | 27.24 GB | **0.0860 ± 0.0012** | **88.3%** | **0.1081 ± 0.0023** | 99% |
| stock IQ3_S | 27.64 GB | 0.1688 ± 0.0019 | 83.3% | 0.1664 ± 0.0031 | |
| **WICK-29GB-R, Q3_K_M** | 29.40 GB | **0.0583 ± 0.0008** | **90.4%** | **0.0719 ± 0.0016** | 92.3% |
| stock Q3_K_M | 29.16 GB | 0.1484 ± 0.0018 | 84.6% | 0.1506 ± 0.0029 | |

- **Less drift than stock at all four**: 51%, 62%, 49% and 61% on wikitext, and 37%, 48%, 35% and 52% on code. The first three are smaller than the stock file, and the last is 0.8% larger.
- **Two write slower.** The 25.09 and 29.40 GB files miss our 97% gate, at 94.7% and 92.3% of stock's speed, timed in turns on one H200. They are released with that on their page.
- **The rounding helps more at the smallest size.** At 24 GB the plan alone scored 0.2180 and 0.2267. Rounding took off 16% on wikitext and 10% on code.
- **They answer.** Each got 10 of 10 short questions right, and none of their 4 long replies looped.
- **The test matches the earlier one.** Our 3-bit file, scored again in this run, came back at 0.1098 and 0.1340, against 0.1097 and 0.1342 before.

**The first version (22 December), at exactly stock's size.** This run shows what the plan and the rounding are each worth. It ran on another card, so the same files score slightly
differently from the table above. Every file has the bytes of the stock file beside it. The plan reused the prices measured
on the Uncensored version below. The two models differ in 78 of the 340 planned tensors, by about 5% each in the ones we sampled. All
files were written from Qwen's BF16 weights and scored against them.

| Size | File | Wiki KLD | Same top word | Code KLD | Speed, share of stock |
|---|---|---|---|---|---|
| 25.82 GB | **WICK-3-R** (plan and rounding) | **0.1600 ± 0.0020** | **84.1%** | **0.1893 ± 0.0036** | 157 t/s, 100% |
| | plan alone | 0.1818 ± 0.0022 | 83.2% | 0.2058 ± 0.0038 | 161 t/s, 103% |
| | stock IQ3_XXS | 0.2658 ± 0.0027 | 79.3% | 0.2653 ± 0.0045 | 157 t/s |
| 30.85 GB | **WICK-4-R** (plan and rounding) | **0.0626 ± 0.0010** | **90.0%** | 0.0900 ± 0.0020 | 170 t/s, 96.6% |
| | plan alone | 0.0690 ± 0.0010 | 89.5% | **0.0894 ± 0.0020** | 170 t/s, 96.6% |
| | stock IQ4_XS | 0.0978 ± 0.0013 | 87.4% | 0.1084 ± 0.0023 | 176 t/s |
| 33.29 GB | **WICK-4-R, Q4_K_M size** | **0.0489 ± 0.0008** | **91.2%** | **0.0624 ± 0.0014** | 173 t/s, 94.0% |
| | plan alone | 0.0530 ± 0.0008 | 90.7% | 0.0628 ± 0.0014 | 175 t/s, 95.1% |
| | stock Q4_K_M | 0.0822 ± 0.0011 | 88.3% | 0.0929 ± 0.0019 | 184 t/s |
| 36.81 GB | **WICK-5-R** (plan and rounding) | **0.0345 ± 0.0005** | **92.2%** | **0.0424 ± 0.0010** | 171 t/s, 95.0% |
| | plan alone | 0.0367 ± 0.0006 | **92.2%** | 0.0427 ± 0.0010 | 170 t/s, 94.4% |
| | stock Q5_K_M | 0.0442 ± 0.0006 | 91.4% | 0.0508 ± 0.0012 | 180 t/s |

- **Less drift at every size**: 40%, 36%, 41% and 22% on wikitext, and 29%, 17%, 33% and 17% on code.
- **Three of the four write slower than stock**, at 94% to 97% of its speed on one H200. The 3-bit file keeps stock's speed. If speed
  matters most at those sizes, the stock file is the better choice.
- **Rounding helped wikitext at every size**, by 6% to 12%. On code it helped only at 3 bits.
- **The gain is smallest at 5 bits**, where the stock file is already close.

The four rounded files were released, then replaced the same day by the files above. They are still in the page's history. The Uncensored files, below, stay on the
same page.

**The Uncensored version, two sizes (21 and 22 December).** These were our first full-size files.

![Figure 4. Qwen 4 35B Uncensored on wikitext-2. WickTrim files are the same size as the stock file at that point.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen4-uncensored-wikitext.svg)

| Size | File | Wiki KLD | Same top word | Answers KLD | Outcome |
|---|---|---|---|---|---|
| 25.82 GB | **WICK-3-R** (plan and rounding) | **0.1624 ± 0.0020** | **83.8%** | not measured | better, released |
| | WICK-3 (plan) | 0.1797 ± 0.0021 | 82.8% | **0.0406** | better, released |
| | stock IQ3_XXS | 0.2675 ± 0.0027 | 79.1% | 0.0743 | |
| 30.85 GB | **WICK-4** (plan) | **0.0661** | **89.7%** | **0.0146** | better, released as a speed exception |
| | stock IQ4_XS | 0.0955 | 87.5% | 0.0253 | |

The plan alone cut drift by a third on wikitext and by almost half on the model's own answers (Figure 5). Rounding cut
wikitext drift by another 10%.

![Figure 5. The same files on the model's own answers in tool work.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen4-uncensored-answers.svg)

**On code** the plan also wins, but the extra gain from rounding is about the size of the error, so read it as "not worse":

| File, 25.82 GB | Code KLD | Same top word, code |
|---|---|---|
| WICK-3-R | **0.1838 ± 0.0035** | **91.7%** |
| WICK-3 | 0.1923 ± 0.0037 | 91.6% |
| stock IQ3_XXS | 0.2422 ± 0.0041 | 90.0% |

**Speed.** At 3 bits all three files write alike (161 to 162 tokens a second on one H200). WICK-4 writes slower than
stock, by an amount that depends on the card:

| Card | WICK-4 | stock IQ4_XS | Share of stock |
|---|---|---|---|
| L40S (three alternating rounds) | 134.7 t/s | 146.1 t/s | 92% |
| 4 x H200 | 172.5 t/s | 180.6 t/s | 96% |
| 1 x H200 (one benchmark) | 175 t/s | 177 t/s | 99% |

### 5.2 Glimmer 1.5 30B: a loss, a cause, and a fix

**First try: worse at both sizes.**

![Figure 6. Glimmer 1.5 30B, first try. Both files drifted several times as much as stock and were not released.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-first-try.svg)

| Size | File | Wiki KLD | Same top word |
|---|---|---|---|
| 11.50 GB | first plan | 0.3450 | 78.0% |
| | stock IQ3_XXS | **0.1054** | **87.5%** |
| 15.26 GB | first plan | 0.1250 | 87.5% |
| | stock IQ4_XS | **0.0218** | **94.3%** |

The prices said the back layers were about 100 times cheaper than the front ones, so the planner starved layers 27 to 51.
The opposite was true.

**Why it failed.** We squeezed one layer at a time to IQ2_XXS and measured the added drift on the wikitext test set.

![Figure 7. Glimmer 1.5 30B, six layers squeezed one at a time. Left: what each really cost. Right: what our estimate said. The layers that cost the most were priced the cheapest.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-probe.svg)

| Layer | Measured KLD added | Estimated drift | Measured over estimated |
|---|---|---|---|
| 4 | 0.0032 | 0.897 | 0.0036 |
| 13 | 0.0023 | 1.096 | 0.0021 |
| 21 | 0.0084 | 0.237 | 0.036 |
| 30 | 0.0085 | 0.017 | 0.50 |
| 38 | 0.0125 | 0.026 | 0.49 |
| 47 | 0.0143 | 0.010 | 1.49 |

The last column should be about the same for every layer. It varies 702 times, against a limit of 8. We suspect the way Glimmer
scales its layer outputs and softens its final scores, but that is unproven in our lab, as we have yet to test.

**Second try: better at 3 bits.** We corrected the prices with six measured layers (section 3.5), planned again at the same
bytes, then re-rounded.

**Does the correction predict real files?** We used the corrected prices to predict the added KLD of four finished Glimmer files that
played no part in the correction:

| Predicted | Measured |
|---|---|
| 0.021 | 0.020 |
| 0.113 | 0.104 |
| 0.099 | 0.124 |
| 0.276 | 0.344 |

All four are within about 20%. The raw prices had put the worst file and the second-best file about level.

![Figure 8. Glimmer 1.5 30B, released files after the second try. The IQ4_XS file is the later, faster one.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-wikitext.svg)

| File, 11.50 GB | Wiki KLD | Same top word | Code KLD | Same top word, code |
|---|---|---|---|---|
| **WICK-3-R** (new plan and rounding) | **0.0683 ± 0.0012** | **90.4%** | 0.0566 ± 0.0014 | **95.2%** |
| new plan alone | 0.0802 ± 0.0012 | 89.2% | **0.0556 ± 0.0013** | **95.2%** |
| stock IQ3_XXS | 0.1053 ± 0.0015 | 87.6% | 0.0816 ± 0.0018 | 94.2% |

WICK-3-R drifts 35% less than stock on wikitext and 31% less on code, and writes 52 tokens a second against 50 on one A100.
The six layers were measured on the same wikitext test, so the code score is the cleaner check of the plan. There the plan
alone is worth 32%, and rounding adds nothing.

**Three more sizes (22 December).** The same corrected prices and the same rounding, with a stock file scored at each size.

| Size | File | Wiki KLD | Same top word | Code KLD | Speed, share of stock | Outcome |
|---|---|---|---|---|---|---|
| 15.26 GB | IQ4_XS size, plan and rounding | **0.0138 ± 0.0003** | **95.5%** | **0.0132 ± 0.0004** | 55 t/s, 88.7% | too slow, not released |
| | plan alone | 0.0174 ± 0.0003 | 95.0% | 0.0141 ± 0.0004 | 55 t/s, 88.7% | |
| | stock IQ4_XS | 0.0219 ± 0.0003 | 94.2% | 0.0185 ± 0.0005 | 62 t/s | |
| 16.94 GB | **WICK-4-R, Q4_K_M size** | **0.0081 ± 0.0002** | **96.6%** | **0.0077 ± 0.0002** | 54 t/s, 104% | better, released |
| | plan alone | 0.0107 ± 0.0002 | 96.1% | 0.0083 ± 0.0002 | 54 t/s, 104% | |
| | stock Q4_K_M | 0.0169 ± 0.0003 | 94.9% | 0.0145 ± 0.0004 | 52 t/s | |
| 19.81 GB | **WICK-5-R** (plan and rounding) | **0.0033 ± 0.0001** | **97.9%** | **0.0031 ± 0.0001** | 48 t/s, 104% | better, released |
| | plan alone | 0.0042 ± 0.0001 | 97.4% | 0.0033 ± 0.0001 | 48 t/s, 104% | |
| | stock Q5_K_M | 0.0052 ± 0.0001 | 97.1% | 0.0045 ± 0.0001 | 46 t/s | |

- **Less drift at all three**: 37%, 52% and 37% on wikitext, and 28%, 47% and 32% on code.
- **This IQ4_XS file failed the speed gate.** It is just as slow before rounding, so the cause is the mix of types the plan chose. Speed is not in
  the price yet (section 10).
- **Rounding was worth 21% to 24% on wikitext** and about 6% on code, where the gain is close to the size of the error.

**IQ4_XS again, planned for speed (22 December).** IQ4_XS was the fastest type on that card, and the plan had moved many tensors off it. So we made four plans of
the same size that keep more tensors at IQ4_XS, timed each, and rounded only the fastest. It keeps 74% of the tensors at IQ4_XS, against 88% in the stock file.

| File, 15.26 GB | Wiki KLD | Same top word | Code KLD | Speed, share of stock |
|---|---|---|---|---|
| **WICK-4-R, IQ4_XS size** (faster plan and rounding) | **0.0153 ± 0.0003** | **95.5%** | **0.0161 ± 0.0005** | 67.5 t/s, 98.9% |
| faster plan alone | 0.0210 ± 0.0004 | 94.6% | 0.0176 ± 0.0005 | 66.1 t/s |
| stock IQ4_XS | 0.0221 ± 0.0004 | 94.2% | 0.0189 ± 0.0005 | 68.2 t/s |

- **31% less drift on wikitext and 15% less on code, at 99% of stock's speed.** The share is the middle of seven rounds, with the two files timed in turns. This file is released.
- **Speed cost some of the gain.** The slower first file drifted 37% less than its stock.
- **Here the rounding did most of the work.** The faster plan alone is worth 5% on wikitext; rounding took off another 27%.

### 5.3 Cascade 3 30B: a tie, a broken file, and a fix

**First try: a tie and a broken file.**

![Figure 9. Cascade 3 30B, all sizes. WICK-14GB-R comes from the second try. The plain mix is our own, made from stock types, because llama.cpp has no file of that size. At 18 GB, WICK-M ties the stock file. Figure 10 shows the later, bigger files.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/cascade-wikitext.svg)

| File | Size | Wiki KLD | Same top word | Answers KLD | Outcome |
|---|---|---|---|---|---|
| WICK-M | 17.98 GB | 0.074 | 88.0% | 0.016 | tie |
| stock, MXFP4 experts | 17.98 GB | 0.074 | | 0.017 | |
| WICK-F | 11.97 GB | 1.071 | 59.1% | 0.307 | broken, removed |
| stock, Q2_0 experts | 10.64 GB | 1.565 | | 0.802 | |

WICK-F could not finish "The capital of France is". We published it before catching that, then removed it and corrected the
model page. The likely reason for both results is the short ladder: nothing between 2.25 bits (Q2_0) and 4.25 bits
(MXFP4) fits these experts, so the planner had little to choose from.

**Second try (22 December): better at 14.3 GB.** This file is meant for 16 GB cards. We rounded every expert tensor at Q2_0 with our
own rounding first, then squeezed each of the 23 expert layers alone to measure what that really cost. The plan put 23 expert tensors at
Q2_0 and 23 at MXFP4, and both kinds were re-rounded. The yardstick is the better of two plain mixes of the same bytes.

| File | Size | Wiki KLD | Same top word | Code KLD | Short questions right | Long replies that looped |
|---|---|---|---|---|---|---|
| **WICK-14GB-R** (plan and rounding) | 14.31 GB | **0.1246 ± 0.0014** | **84.7%** | **0.0542 ± 0.0014** | 9 of 10 | 0 of 4 |
| plain mix, down experts at Q2_0 | 14.31 GB | 0.5716 ± 0.0044 | 69.1% | 0.2464 ± 0.0032 | 9 of 10 | 1 of 4 |
| plain mix, every other layer at Q2_0 | 14.31 GB | 0.7772 ± 0.0056 | 64.4% | 0.3225 ± 0.0040 | 8 of 10 | 3 of 4 |
| our plan, llama.cpp's rounding | 14.31 GB | 0.5965 ± 0.0041 | 68.2% | 0.2957 ± 0.0034 | 6 of 10 | 3 of 4 |
| all experts at Q2_0, our rounding | 10.64 GB | 0.2724 ± 0.0027 | 78.2% | 0.1079 ± 0.0021 | 9 of 10 | 0 of 4 |
| stock, all experts at MXFP4 | 17.98 GB | 0.0750 ± 0.0009 | 88.3% | 0.0282 ± 0.0010 | 9 of 10 | 0 of 4 |

- **78% less drift at the same size**, on wikitext and on code, at the same speed (210 against 209 tokens a second on one A100).
- **A bigger file is still closer.** At 17.98 GB stock drifts 0.075 and our rounded file below 0.053, but neither fits whole on a 16 GB card.
- **The rounding did the work.** The plan with ordinary rounding was slightly worse than the plain mix. It was priced for rounded
  tensors, so that is not the job it was made for. We did not round the plain mix, so what the plan itself adds here is unknown.
- **Q2_0 becomes far better with rounding.** With every expert at Q2_0, stock scored 1.565 in the first run and our rounding 0.272 in
  this one, at the same size. It misses our 80% floor for the same top word, so it was not released.

WICK-14GB-R is released. How it runs on a real 16 GB card, and how it does on jobs, is unproven in our lab, as we have yet to test.

**Two bigger sizes, rounding only (22 December).** Here every expert has one type and everything else is Q8_0, exactly as in the stock file beside it. There was
nothing to plan, so this measures our rounding alone.

![Figure 10. Cascade 3 30B, bigger sizes. Each pair has the same types and the same bytes; only the rounding differs. All three of our files are released.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/cascade-larger-wikitext.svg)

| Size | File | Wiki KLD | Same top word | Code KLD | Speed | Outcome |
|---|---|---|---|---|---|---|
| 17.98 GB | **WICK-18GB-R**, MXFP4 experts, our rounding | **0.0526 ± 0.0008** | **89.9%** | **0.0243 ± 0.0009** | 200 t/s, 100% | better, released |
| | stock, MXFP4 experts | 0.0747 ± 0.0009 | 88.3% | 0.0282 ± 0.0011 | 200 t/s | |
| 22.57 GB | **WICK-23GB-R**, Q5_0 experts, our rounding | 0.0315 ± 0.0006 | 92.5% | **0.0121 ± 0.0006** | 202 t/s, 100% | tie on wikitext, released |
| | stock, Q5_0 experts | 0.0320 ± 0.0006 | 92.5% | 0.0133 ± 0.0007 | 202 t/s | |

- **At 18 GB, 30% less drift** on wikitext and 14% less on code, at the same speed on one A100. All four files got 9 of 10 short questions right, and none of their long replies looped.
- **At 22.6 GB, a small gain.** Wikitext drift fell 2%, well within the error. Code drift fell 9%, about the size of the two margins added together. It is still the
  closest of our Cascade files to the full model, so we released it.
**Against IQ4_NL and other people's files (23 December).** Many public files of this model store the experts at IQ4_NL, 0.9 GB more than our 18 GB file. We made that
file ourselves, rounded it our way, and scored three public files beside it, all on the same texts and against the same full model.

| Size | File | Wiki KLD | Same top word | Code KLD |
|---|---|---|---|---|
| 18.90 GB | **WICK-19GB-R**, IQ4_NL experts, our rounding | **0.0366 ± 0.0006** | **91.8%** | **0.0147 ± 0.0006** |
| 18.90 GB | IQ4_NL experts, llama.cpp's rounding | 0.0403 ± 0.0007 | 91.3% | 0.0163 ± 0.0008 |
| 18.90 GB | [Xylolabs](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) IQ4_NL_M | 0.0404 ± 0.0006 | 91.3% | 0.0165 ± 0.0007 |
| 17.98 GB | WICK-18GB-R, MXFP4 experts, our rounding | 0.0526 ± 0.0008 | 89.9% | 0.0243 ± 0.0009 |
| 17.94 GB | [Xylolabs](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) IQ4_XS | 0.0814 ± 0.0009 | 87.9% | 0.0351 ± 0.0011 |
| 17.97 GB | [mradermacher](https://huggingface.co/mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-i1-GGUF) i1 IQ4_XS | 0.1180 ± 0.0012 | 85.1% | 0.0540 ± 0.0015 |

- **Plain IQ4_NL beats our 18 GB file.** It drifts 23% less on wikitext and 33% less on code for 5% more bytes, and writes no slower. If the extra 0.9 GB fits,
  IQ4_NL is the better choice.
- **Our rounding still helps there.** It took 9% off IQ4_NL's drift on wikitext and 10% on code. The code gain is only just outside the error.
- **Among files of about 18 GB, ours is the closest of the three we scored**: 35% less drift than Xylolabs' and 55% less than mradermacher's on wikitext.
- **What we should have done first.** We released the 18 GB file before scoring the next type up. The rounded IQ4_NL file is now
  released as WICK-19GB-R. Asked after its release, it got 9 of 10 short questions right and none of its 4 long replies looped, the same as the 18 GB file.

**In-between sizes, mixed from finished files (23 December).** Three of our Cascade files hold the same experts, rounded at three types: Q2_0, MXFP4 and IQ4_NL.
So a file of another size can be put together by taking each expert tensor from one of them, with nothing rounded again. The planner chose which, from the
layer-by-layer prices of the 14.31 GB file, scaled to the wikitext test scores of our four finished files. We found no stock llama.cpp file at these sizes, so we scored four public files of about the same size instead.

![Figure 11. Cascade 3 30B, our files of 14 to 17 GB beside public files of about the same size. Both mixes are released.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/cascade-mix.svg)

| Size | File | Wiki KLD | Same top word | Code KLD | Outcome |
|---|---|---|---|---|---|
| 13.85 GB | [netprojects](https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) LayerFit Q2_0_M | 0.2535 ± 0.0025 | 78.7% | 0.0893 ± 0.0020 | |
| 14.31 GB | WICK-14GB-R | 0.1246 ± 0.0014 | 84.7% | 0.0542 ± 0.0014 | released |
| 15.19 GB | **mix**: 18 expert tensors at Q2_0, 24 at MXFP4, 4 at IQ4_NL | **0.1130 ± 0.0013** | 85.6% | **0.0477 ± 0.0012** | released |
| 16.00 GB | **mix**: 13, 28 and 5 | **0.0981 ± 0.0012** | 86.4% | **0.0423 ± 0.0012** | released |
| 16.00 GB | netprojects LayerFit Q2_0_L | 0.1579 ± 0.0018 | 83.3% | 0.0554 ± 0.0012 | |
| 17.00 GB | **mix**: 7, 32 and 7 | **0.0778 ± 0.0009** | 87.9% | **0.0317 ± 0.0009** | released |
| 17.04 GB | [Xylolabs](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) Q3_M | 0.1045 ± 0.0011 | 86.2% | 0.0451 ± 0.0012 | |
| 17.12 GB | [FiskQ](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) MXFP4 | 0.0993 ± 0.0014 | 86.5% | 0.0543 ± 0.0012 | |
| 17.98 GB | WICK-18GB-R, MXFP4 experts | **0.0526 ± 0.0008** | 89.9% | 0.0243 ± 0.0009 | released |
| 17.98 GB | mix: 3, 19 and 24 | 0.0556 ± 0.0008 | 89.8% | 0.0233 ± 0.0008 | no gain |

- **At 16 GB, 38% less drift** than netprojects' file on wikitext and 24% less on code.
- **At 17 GB, 26% less** than Xylolabs' file on wikitext and 30% less on code, and 22% and 42% less than FiskQ's.
- **At 15.2 GB** we found no public file to compare with. It drifts 9% less than our 14.31 GB file on wikitext and 12% less on code, for 0.9 GB more.
- **At 18 GB, no gain.** The mix has the same bytes as WICK-18GB-R, drifts 6% more on wikitext and is level on code. Giving every expert the same type was as good there.
- **The last gigabyte matters most.** Going from 17.0 to 18.0 GB takes a third off the drift. Even llama.cpp's own 18 GB file (0.0747) is a little
  closer on wikitext than our 17 GB mix, so take an 18 GB file wherever it fits.
- **The prices were too low.** All four mixes drifted 18% to 32% more than the planner expected.

All four mixes got 9 of 10 short questions right, none of their long replies looped, and they write as fast as the 18 GB file. The three smaller ones are
released as WICK-15GB-R, WICK-16GB-R and WICK-17GB-R. They are for cards that can't fit the 18 GB file.
Their plans, the script that made them and the raw scores are in [runs/cascade-sizes](https://github.com/MouseWurX/WickTrim/tree/main/runs/cascade-sizes).

### 5.4 Qwen3-4B: the first test of the plan

This pilot of 27 and 28 November used a simpler price: a Fisher estimate without job weighting or the grammar mask.

| At the size of | Stock | Types by part | Types by part and by word | Types by part, importance-matrix price |
|---|---|---|---|---|
| Q4_K_M | 0.0473 | **0.0295** | 0.0360 | 0.0429 |
| Q3_K_M | 0.155 | 0.082 | **0.080** | |

- **By part** means a type per tensor. It drifted 38% less than stock at Q4_K_M's size and 47% less at Q3_K_M's.
- **By word** also splits the output head into bands of common and rare words. It hurt at the larger size and helped by
  2% at the smaller one. Stock llama.cpp cannot load such a file, so we dropped the idea.
- **The price matters.** The same planner with an importance-matrix price got only 9% instead of 38%.
- **Closeness did not become jobs.** On 65 held-out jobs the 38%-closer file passed 8 and stock passed 10, a gap inside
  one round's noise.

### 5.5 Qwen3-0.6B: the first files from the packaged program

The [WickTrim program](https://github.com/MouseWurX/WickTrim) runs the whole method by itself. Its first complete file was a
quick run on a processor, with little text read, so the numbers are rough. It is also our first comparison with llama.cpp's own
size-targeting planner.

| File, 0.35 GB | Wiki KLD | Same top word | Finishes "The capital of France is" |
|---|---|---|---|
| WickTrim | **0.357 ± 0.009** | **70.3%** | no |
| llama.cpp's planner | 0.463 ± 0.009 | 65.6% | yes |
| stock IQ3_XXS | 0.770 ± 0.013 | 57.6% | no |

WickTrim's file is the closest of the three, and it is still broken: it fails a question the full model answers. A model this
small has little to spare at 3 bits.

**Second run (22 December): better, and it answers.** The program now also plans the output head and the token table, which it used to leave at stock's types. At the
same size and in another quick run, it chose IQ4_XS for the head and IQ3_S for the token table.

| File, 0.35 GB | Wiki KLD | Same top word | Finishes "The capital of France is" |
|---|---|---|---|
| WickTrim, second run | **0.218 ± 0.005** | **75.1%** | yes |
| llama.cpp's planner | 0.463 ± 0.009 | 65.6% | yes |
| stock IQ3_XXS | 0.770 ± 0.013 | 57.6% | no |

That is 39% less drift than the first run. Those two parts are about half of a model this small and only a few percent of a 30B one, so expect a much smaller gain
there. At full size it is unproven in our lab, as we have yet to test. A comparison with llama.cpp's planner on a full-size model is unproven in our lab, as we have
yet to test.

**Third run (23 December): code as well, and slower.** The program now also reads and tests on source code, and checks that its plan would win before it spends time on rounding. This was another quick run on
a processor, 67 minutes. The same stock file scores a little differently from run to run, so compare only within this table.

| File, 0.35 GB | Wiki KLD | Same top word | Code KLD | Tokens a second, three timings |
|---|---|---|---|---|
| WickTrim, third run | **0.270 ± 0.006** | **71.4%** | **0.195 ± 0.005** | 31, 33, 34 |
| llama.cpp's planner | 0.469 ± 0.009 | 64.9% | 0.360 ± 0.009 | 36, 41, 42 |
| stock IQ3_XXS | 0.801 ± 0.013 | 56.2% | 0.629 ± 0.014 | 29, 31, 37 |

- **Closer than llama.cpp's planner**, by 42% on wikitext and 46% on code. Ours names the capital of France, and the planner's file does not.
- **The program calls it "slower".** It writes at 80% to 84% of the speed of the planner's file on this processor, under the 90% the program asks for.
- **On wikitext alone the second run did better** (0.218), because it read nothing but wikitext. We did not score that file on code.

**Fourth run (25 December): every part tested for real.** The three runs above planned from calculated prices. The program's next version, in
the public code since 26 December, squeezes each of the model's 197 parts alone to each of 24 types and measures the drift on Wikipedia text and on code. That is 4,728 tests on each
text. They took 22 minutes on one home graphics card. The rest of the run took 4.7 hours on four processor cores.

It then has to pass three checks. Four whole test layouts landed within 3.2% of the sum of their parts. The planned file, before any rounding, had to drift less than every
rival file of its size on both texts. And our rounding, tried on 3 of 28 layers, had to help on both: it took off 36%.

| File | MB | Wiki KLD | Code KLD | Tokens a second |
|---|---|---|---|---|
| **WickTrim, our plan and rounding** | 345.9 | **0.0492 ± 0.0004** | **0.0339 ± 0.0005** | 41.9 |
| the same plan, ordinary rounding | 345.9 | 0.0705 ± 0.0006 | 0.0496 ± 0.0007 | not timed |
| llama.cpp's planner | 345.8 | 0.0809 ± 0.0007 | 0.0587 ± 0.0008 | 44.1 |
| Unsloth Q3_K_M | 347.1 | 0.2283 ± 0.0018 | 0.1775 ± 0.0019 | 43.5 |
| bartowski IQ3_XXS | 345.9 | 0.6941 ± 0.0045 | 0.5807 ± 0.0053 | 28.9 |
| mradermacher i1 IQ3_XXS | 345.9 | 0.6985 ± 0.0046 | 0.5921 ± 0.0054 | 28.1 |
| bartowski Q2_K | 347.3 | 0.8787 ± 0.0057 | 0.8214 ± 0.0067 | 46.8 |
| mradermacher i1 Q2_K | 347.3 | 0.8852 ± 0.0057 | 0.8369 ± 0.0068 | 44.6 |
| mradermacher Q2_K | 347.3 | 3.1067 ± 0.0134 | 2.7815 ± 0.0158 | 45.8 |

- **Closer than all of them on both texts.** llama.cpp's planner is the only near rival. Ours drifts 39% less on Wikipedia and 42% less on code. Its file has ordinary
  rounding. With ordinary rounding on both, ours drifts 13% and 16% less, so the plan and the rounding both help.
- **The rounding took off 30% on Wikipedia and 32% on code.**
- **The program calls it "slower".** It writes at 95% of the speed of the planner's file, but just under 90% of the fastest rival's, bartowski's Q2_K. Speeds are from four processor cores.
- **Not a fully separate last test.** No price, plan or rounding was made on this text. But the two checks before the full rounding read the same 32 pieces, as a pass or fail.
- **Much of the lead over the public files probably comes from the word table.** It is about a quarter of this model's weights. bartowski's and mradermacher's files store it twice, which costs them 107 to
  128 MB. Unsloth's and the planner's store it once. On a 30B model the table is a few percent, so expect a much smaller lead there.
- **Not comparable with the runs above.** This one read other text, so compare only within the table. No large model has had this treatment yet, so what it is worth there is unproven in our lab, as we have
  yet to test.

### 5.6 Against GSQ-RCO files: about level on Qwen 4 with one loss on code, a win and a loss on Glimmer

**Qwen 4.** ISTA DASLab publish [Qwen 4 35B at IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), made with GSQ rounding and RCO's choice
of types. We scored it on the same texts against the same BF16 reference.

**What is in each download.** Qwen 4 comes in two parts: the model part, which runs on the graphics card, and a large word table (the n-gram table),
which can stay in RAM. Every file here has the full table; nothing was removed. Ours is inside the one file, stored at 4 bits. ISTA DASLab ship theirs
as a separate file, and we scored their 8-bit one. The table below shows both parts and the total.

![Figure 12. Qwen 4 35B at 3 bits, with ISTA DASLab's GSQ-RCO file. The sizes beside the names are the model part only; every file also has its full word table. Our file at their size has their word tables and no learned rounding. The released file was scored in a later run on another card, where theirs scored 0.117.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen4-gsq-wikitext.svg)

| File | Full download | Model part | Word table | Wiki KLD | Same top word | Code KLD | Speed |
|---|---|---|---|---|---|---|---|
| **ISTA DASLab's GSQ-RCO file** | 37.3 GB, two files | 15.5 GB | 21.8 GB, 8 bits | **0.1158 ± 0.0016** | **86.8%** | **0.1279 ± 0.0027** | 168 t/s |
| our plan at their size, llama.cpp's rounding, their word tables | 37.3 GB | 15.5 GB | 21.8 GB, 8 bits | 0.1381 ± 0.0018 | 85.4% | 0.1577 ± 0.0031 | 170 t/s |
| their planned tensors, everything else as in our file | 25.9 GB | 14.4 GB | 11.5 GB, 4 bits | 0.1651 ± 0.0020 | 83.8% | 0.1849 ± 0.0036 | 157 t/s |
| the first version of our 3-bit file (WICK-3-R) | 25.8 GB, one file | 14.3 GB | 11.5 GB, 4 bits | 0.1600 ± 0.0020 | 84.1% | 0.1893 ± 0.0036 | 157 t/s |

- **With the same size of model part and the same word table, theirs wins.** Our plan drifted 19% more on wikitext and 23% more on code. Our file had no learned rounding and
  theirs did, so this does not compare the two plans alone. Our plan with our rounding at that size is unproven in our lab, as we
  have yet to test.
- **The first version of our file was further behind**, 0.160 against 0.116. It is also the smaller download, 25.8 GB against 37.3 GB: the model part is 1.2 GB
  smaller, and the word table is 10.2 GB smaller because it is stored at 4 bits instead of 8.
- **The parts we don't plan matter.** With our word tables and small matrices in place of theirs, their file rose from 0.116 to 0.165, about level
  with ours: ours is 3% lower on wikitext, and the gap on code is within the error.

**Which part is it?** We then went the other way: we took that first version and swapped in one group of their parts at a time. This ran on another card,
so the two starting files score slightly differently from the table above.

| Our 3-bit file with | Wiki KLD | Same top word | Code KLD |
|---|---|---|---|
| nothing swapped | 0.1609 ± 0.0020 | 83.7% | 0.1890 ± 0.0036 |
| their n-gram table (8 bits) | 0.1592 ± 0.0020 | 83.8% | 0.1876 ± 0.0036 |
| their token table | 0.1589 ± 0.0020 | 83.8% | 0.1885 ± 0.0036 |
| **their joining matrices** | **0.1086 ± 0.0015** | **87.0%** | **0.1328 ± 0.0027** |
| all three | 0.1069 ± 0.0015 | 87.1% | 0.1303 ± 0.0027 |
| ISTA DASLab's own file, for comparison | 0.1165 ± 0.0016 | 86.7% | 0.1284 ± 0.0027 |

- **The joining matrices are nearly the whole gap.** These are small tensors, named `hc_*` in the file. Our first version kept them at IQ3_XXS in 0.13 GB, as
  the stock file does. Theirs keeps them at Q8_0 in 0.36 GB.
- **With them, our file passed theirs on wikitext** and came out level on code, within the error. That was a mixed test file, not a release.
- **The two word tables hardly matter**: each swap is within the error.

**The released file now has this fix**, made from Qwen's own weights (section 5.1). Both files were scored on the same kind of card:

| File | Full download | Model part | Word table | Wiki KLD | Same top word | Code KLD |
|---|---|---|---|---|---|---|
| **our released 3-bit file (WICK-3-R)** | 26.1 GB, one file | 14.6 GB | 11.5 GB, 4 bits | **0.1097 ± 0.0015** | **86.9%** | 0.1342 ± 0.0027 |
| ISTA DASLab's GSQ-RCO file | 37.3 GB, two files | 15.5 GB | 21.8 GB, 8 bits | 0.1165 ± 0.0016 | 86.7% | **0.1284 ± 0.0027** |

- **On wikitext ours is 6% lower. On code theirs is 4% lower**, just past the error. We call it about level.
- **Ours is the smaller file**, by 1.0 GB in the model part and 11.2 GB in the download.
- **The fix is theirs.** We found it by taking their file apart. Our importance matrix read other Wikipedia text, which may help us on wikitext.

**Two makers, seven files (23 December).** [Xylolabs](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-GSQ-RCO-GGUF) also publish GSQ-RCO files of this model. We scored two of theirs
and five of ISTA DASLab's beside three of ours, in one run, on the same texts and against the same full model. Every file here used the same 8-bit word table (21.8 GB), so
only the model parts differ. That is why our scores are slightly lower than in the table above: with its own 4-bit table, our 3-bit file scored 0.1097 and 0.1342 again.
Two sizes are given, because the makers keep different parts at high precision, and some of those can stay in RAM.

![Figure 13. Qwen 4 35B at 3 bits beside GSQ-RCO files from two makers, ordered by the room they take on the graphics card. Every file used the same 8-bit word table.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen4-gsq-both.svg)

| Model part | On the card | File | Wiki KLD | Same top word | Code KLD |
|---|---|---|---|---|---|
| 14.46 GB | 12.96 GB | ISTA DASLab Q3_K_XXS | 0.1963 ± 0.0026 | 82.8% | 0.2135 ± 0.0042 |
| 14.46 GB | 12.96 GB | ISTA DASLab Q2_K_XL | 0.1543 ± 0.0020 | 84.5% | 0.1652 ± 0.0034 |
| 14.46 GB | 13.56 GB | Xylolabs Q2_K_XL | 0.1395 ± 0.0019 | 85.4% | 0.1474 ± 0.0030 |
| 14.57 GB | 13.96 GB | **WICK-3-R, ours** | 0.1073 ± 0.0015 | 86.9% | 0.1313 ± 0.0027 |
| 15.54 GB | 14.03 GB | ISTA DASLab IQ3_XXS | 0.1165 ± 0.0016 | 86.7% | 0.1284 ± 0.0027 |
| 15.54 GB | 14.63 GB | Xylolabs IQ3_XXS | **0.1054 ± 0.0015** | **87.3%** | **0.1166 ± 0.0025** |
| 18.77 GB | 17.27 GB | ISTA DASLab Q3_K_XL | 0.0697 ± 0.0011 | 89.4% | 0.0828 ± 0.0019 |
| 19.55 GB | 18.94 GB | **WICK-4-R, IQ4_XS size, ours** | 0.0458 ± 0.0007 | 91.6% | 0.0526 ± 0.0013 |
| 20.92 GB | 19.42 GB | ISTA DASLab Q4_K_S | 0.0444 ± 0.0007 | 91.6% | 0.0507 ± 0.0012 |
| 22.22 GB | 21.36 GB | **WICK-4-R, Q4_K_M size, ours** | 0.0339 ± 0.0006 | 92.5% | 0.0376 ± 0.0009 |

Bold scores are the lowest at 3 bits.

- **With the same size of model part, ours wins.** At about 14.5 GB it drifts 23% less than Xylolabs' file on wikitext and 11% less on code, and 30% and 21% less than ISTA DASLab's
  Q2_K_XL. On the graphics card ours takes more room than they do, by 0.4 GB and 1.0 GB, so part of that lead is paid for.
- **Xylolabs' next file up beats ours on code.** Their IQ3_XXS takes 0.7 GB more on the card and 1.0 GB more in the model part. Wikitext is level, within the error, but ours drifts 13%
  more on code. If it fits your card, it is the closer 3-bit file.
- **With the same room on the card, we are about level with ISTA DASLab.** Ours is 8% lower on wikitext and level on code.
- **At 4 bits, about level too.** ISTA DASLab's Q4_K_S is 3% lower on wikitext and level on code. Our IQ4_XS size file is 1.4 GB smaller in the model part and 0.5 GB smaller on
  the card.
- **Speed is about the same**: ours wrote at 100% of ISTA DASLab's IQ3_XXS and 101% of their Q4_K_S, inside the spread between runs. We did not time Xylolabs' files.
- We did not score every size either maker publishes.

**The four sizes in between (23 December).** Their plans and raw scores are in [runs/qwen4-in-between](https://github.com/MouseWurX/WickTrim/tree/main/runs/qwen4-in-between). The same test with the same 8-bit word table, by room on the card. Two of the rival files are the ones from the table above, scored on another kind of card.

| On the card | File | Wiki KLD | Code KLD |
|---|---|---|---|
| 11.95 GB | **WICK-24GB-R, ours** | 0.1812 | 0.2015 |
| 11.89 GB | ISTA DASLab IQ2_S | 0.2056 | 0.2102 |
| 12.48 GB | Xylolabs IQ2_S | **0.1785** | **0.1839** |
| 12.96 GB | **WICK-25GB-R, ours** | **0.1394** | 0.1689 |
| 12.96 GB | ISTA DASLab Q2_K_XL | 0.1543 | 0.1652 |
| 13.56 GB | Xylolabs Q2_K_XL | 0.1395 | **0.1474** |
| 15.11 GB | **WICK-27GB-R, ours** | 0.0849 | 0.1055 |
| 15.11 GB | ISTA DASLab IQ3_S | 0.0935 | 0.1066 |
| 15.71 GB | Xylolabs IQ3_S | **0.0848** | **0.0939** |
| 17.27 GB | **WICK-29GB-R, ours** | **0.0571** | **0.0677** |
| 17.27 GB | ISTA DASLab Q3_K_XL | 0.0697 | 0.0828 |

- **Against ISTA DASLab, with the same room on the card, ours is ahead on wikitext**: 12%, 10%, 9% and 18% less drift. On code it is 18% ahead at 17 GB and within a few percent at the other three.
- **Against Xylolabs' files, which take 0.5 to 0.6 GB more, wikitext is level and code is a loss**: ours drifts 10%, 15% and 12% more. If the extra room fits your card, theirs is the closer file on code.
- **The extra room probably explains most of that.** Drawing a straight line between our own sizes puts ours within about 1% of theirs on code at their exact sizes, and 9% to 14% lower on wikitext. This is an estimate. We have not made
  or measured files of those sizes.
- We did not score a Xylolabs file near 17 GB.

**Glimmer 1.5 30B (23 December).** Two groups publish GSQ-RCO files of this model: [ISTA DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) and
[Xylolabs](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF). We scored eight of their files beside two of ours, in one run, on the same texts and against the same full
model. Files are compared by the room they take on the graphics card, because ISTA DASLab keep the token table at BF16, and that table can stay in RAM.

![Figure 14. Glimmer 1.5 30B at 3 bits. The three files at the top take 10.73 to 10.75 GB on the graphics card. llama.cpp's file has the same size as ours and was scored earlier on the same test.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-gsq.svg)

| On the card | Download | File | Wiki KLD | Same top word | Code KLD |
|---|---|---|---|---|---|
| 8.30 GB | 10.99 GB | ISTA DASLab IQ2_XS | 0.2052 ± 0.0028 | 83.3% | 0.1419 ± 0.0030 |
| 9.12 GB | 11.81 GB | ISTA DASLab IQ2_S | 0.1577 ± 0.0024 | 85.8% | 0.1189 ± 0.0027 |
| 9.92 GB | 10.67 GB | Xylolabs IQ2_XXS | 0.0890 ± 0.0013 | 88.9% | 0.0647 ± 0.0015 |
| 9.94 GB | 12.63 GB | ISTA DASLab IQ3_XXS | 0.1164 ± 0.0019 | 87.8% | 0.0932 ± 0.0023 |
| 10.73 GB | 11.48 GB | Xylolabs IQ2_XS | **0.0644 ± 0.0010** | 90.3% | **0.0505 ± 0.0012** |
| 10.74 GB | 11.50 GB | **WICK-3-R, ours** | 0.0683 ± 0.0012 | **90.4%** | 0.0566 ± 0.0014 |
| 10.75 GB | 13.44 GB | ISTA DASLab IQ3_S | 0.0741 ± 0.0013 | 89.9% | 0.0599 ± 0.0015 |
| 11.67 GB | 12.42 GB | Xylolabs IQ3_XXS | 0.0443 ± 0.0008 | 92.1% | 0.0348 ± 0.0009 |
| 13.35 GB | 14.10 GB | Xylolabs Q3_K_XL | 0.0223 ± 0.0004 | 94.3% | 0.0208 ± 0.0006 |
| 14.50 GB | 15.26 GB | **WICK-4-R, IQ4_XS size, ours** | 0.0153 ± 0.0003 | 95.5% | 0.0161 ± 0.0005 |

- **This is our first 3-bit file.** Section 5.10 has the one that replaced it.
- **We lose to Xylolabs at the same size.** Our file drifts 6% more on wikitext and 12% more on code. Both gaps are past the error, and the gap on wikitext is wider on fresh text (section 5.8).
- **We beat ISTA DASLab with the same room on the card**: 8% less drift on wikitext and 6% less on code, and a download 1.9 GB smaller. The code gap is only just
  past the error.
- **Xylolabs' next file up is a better buy than ours at 3 bits.** For 0.9 GB more it drifts 35% less.
- **At 4 bits there is no fair pair.** Our IQ4_XS size file is the closest of the ten, but also the biggest.
- **Speed is about the same.** Ours wrote at 103% of ISTA DASLab's speed and 101% of Xylolabs', inside the spread between runs.
- Xylolabs and ISTA DASLab both use GSQ and RCO and still differ by 13% on wikitext at this size, so the name of a method does not settle the result.

### 5.7 NemoChonk 95B: a first file at 2 bits

[NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is Mistral's mixture-of-experts model, and the largest we have tried. Mistral ship its experts in MXFP4, already at about
4 bits, so our reference is the [53 GB GGUF](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) that keeps them as shipped. All files were scored in the same way on one A100, over 16 pieces of 2,048 tokens a text.

| Size | File | Wiki KLD | Same top word | Code KLD | Same top word |
|---|---|---|---|---|---|
| 29.8 GB | **WICK-2-R, ours** | **0.0944 ± 0.0018** | **88.1%** | **0.1063 ± 0.0032** | **93.3%** |
| 28.2 GB | Xylolabs GSQ-RCO IQ2_XXS | 0.1073 | 87.2% | 0.3100 | 87.8% |
| 26.8 GB | Unsloth UD-IQ2_XXS | 0.2418 | 81.0% | 0.1879 | 91.0% |
| 29.8 GB | our plan, llama.cpp's rounding | 0.4651 ± 0.0062 | 73.5% | 0.3396 ± 0.0076 | 87.3% |
| 28.7 GB | plain IQ2_XXS mix, made by us | 0.5854 ± 0.0074 | 70.5% | 0.3936 ± 0.0084 | 86.4% |

- **Ours is the biggest of the three released files**, by 1.6 GB over Xylolabs' and 3.1 GB over Unsloth's. The experts take the same 24.36 GB in ours as in Xylolabs'. The
  rest is in the smaller parts, which we keep at 8 bits. We have not tested what the same extra space would do for theirs.
- **On code, a clear lead.** Ours drifts 66% less than Xylolabs' file and 43% less than Unsloth's.
- **On wikitext, a small one over Xylolabs.** It is 12%, and the next point is a reason to be careful with it. Against Unsloth's file it is 61%.
- **The plan has seen the test texts.** To correct the prices we squeezed eight of the 28 expert layers one at a time and scored each on both test texts. The rounding never read
  either one, but about half of the text behind the prices, and part of the rounding text, comes from the training part of the same wikitext collection. Section 5.8 scores
  the same files on text that no step has touched.
- **The prices were wrong again, and this time we knew before planning.** Measured over estimated drift varied 171 times across those eight layers, against a limit of 8.
  Glimmer's first plan failed for this reason. Here the corrected prices went into the first plan.
- **Most of the gain is the rounding.** The plan alone took 21% off the plain mix's drift on wikitext and 14% on code. The rounding then took off 80% and 69%.
- **The plain mix is a weak yardstick.** Unsloth's smaller file drifts 59% less than it on wikitext, so we don't lead with that gap.
- **Speed is the same as the plain mix**: 89.1 tokens a second against 89.3 on the A100. We did not time the other two files.
- **It answers.** It got 10 of 10 short questions right. None of its 4 long replies looped, though one ran out of room before its answer; the plain mix looped in 1 of 4 and also left that one unfinished.
- **A 3-bit file is much closer.** Xylolabs' 41.4 GB IQ3_XXS drifts 0.0298 on wikitext and 0.0437 on code, and Unsloth's 0.0470 and 0.0491. Section 5.9 has ours.

### 5.8 On fresh text: NemoChonk holds up, Glimmer's gap grows

Glimmer's plan used scores on the wikitext test, and NemoChonk's used scores on both tests. So we scored both files again, beside rival files, on three texts that no plan, price or rounding of ours has read:

- **Wikipedia:** articles as of April 2026, none of them in wikitext-2.
- **C code:** zstd, libuv and LevelDB (C and C++).
- **Other code:** Flask, ripgrep and Vue (Python, Rust and TypeScript).

Each text is 32 pieces of 2,048 tokens. Every file of a model was scored in one run on one A100. These texts are harder than the ones in the sections above, so compare only within a table.

| Glimmer 1.5 30B | Download | Wikipedia | C code | Other code |
|---|---|---|---|---|
| Xylolabs IQ2_XS | 11.48 GB | **0.0850 ± 0.0013** | **0.0928 ± 0.0019** | **0.1006 ± 0.0018** |
| **WICK-3-R, ours** | 11.50 GB | 0.1006 ± 0.0016 | 0.1015 ± 0.0021 | 0.1171 ± 0.0022 |
| ISTA DASLab IQ3_S | 13.44 GB | 0.1067 ± 0.0018 | 0.1106 ± 0.0024 | 0.1277 ± 0.0024 |
| ISTA DASLab IQ3_XXS | 12.63 GB | 0.1687 ± 0.0027 | 0.1633 ± 0.0032 | 0.1887 ± 0.0032 |
| Xylolabs IQ3_XXS | 12.42 GB | 0.0562 ± 0.0009 | 0.0656 ± 0.0015 | 0.0670 ± 0.0013 |
| Xylolabs Q3_K_XL | 14.10 GB | 0.0308 ± 0.0006 | 0.0351 ± 0.0010 | 0.0384 ± 0.0008 |

| NemoChonk 95B | Download | Wikipedia | C code | Other code |
|---|---|---|---|---|
| **WICK-2-R, ours** | 29.83 GB | **0.1143 ± 0.0015** | **0.1997 ± 0.0033** | **0.1596 ± 0.0028** |
| Xylolabs IQ2_XXS | 28.21 GB | 0.1331 ± 0.0019 | 0.8383 ± 0.0081 | 0.5261 ± 0.0061 |
| Unsloth UD-IQ2_XXS | 26.76 GB | 0.2629 ± 0.0032 | 0.3355 ± 0.0049 | 0.2456 ± 0.0038 |
| Xylolabs IQ3_XXS | 41.38 GB | 0.0372 ± 0.0006 | 0.0793 ± 0.0016 | 0.0604 ± 0.0012 |
| Unsloth UD-IQ3_XXS | 41.40 GB | 0.0509 ± 0.0009 | 0.0887 ± 0.0017 | 0.0615 ± 0.0014 |

- **NemoChonk: ahead of both 2-bit rivals on all three.** Ours drifts 14%, 76% and 70% less than Xylolabs' file, which is 1.6 GB smaller, and 57%, 40% and 35% less than Unsloth's, which is 3.1 GB smaller.
- **Glimmer: Xylolabs' file is better at our size.** Ours drifts 18%, 9% and 16% more. The older tests said 6% and 12%. Section 5.10 has the file that replaced this one.
- **Glimmer against ISTA DASLab: still ahead.** With the same room on the card (their IQ3_S), ours drifts 6%, 8% and 8% less. All three gaps are past the two margins of error together.
- **The old Wikipedia test flattered our Glimmer file.** That is what a plan checked on its own test would do, though the new text may also differ in other ways. We take the fresh scores as the result.
- **Our Qwen 4 and Cascade files have not been scored on these texts.** That is unproven in our lab, as we have yet to test. Section 5.11 has the larger Glimmer files.

### 5.9 NemoChonk 95B: five sizes on fresh text

We made four more sizes on 23 December and scored them on the three fresh texts of section 5.8. The 29.83 GB file came back with the same scores as before, so both runs are one test.

![Figure 15. NemoChonk 95B on fresh Wikipedia text, by download size, with every file we have scored. Each maker's files are joined up. "Xylolabs other" is their regular files, not labelled GSQ-RCO.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/nemochonk-fresh-wiki.svg)

| Download | File | Wikipedia | C code | Other code | Speed | Looped |
|---|---|---|---|---|---|---|
| 26.76 GB | Unsloth UD-IQ2_XXS | 0.2629 ± 0.0032 | 0.3355 ± 0.0049 | 0.2456 ± 0.0038 | | |
| 27.32 GB | **WICK-27GB-R, ours** | **0.1280 ± 0.0016** | **0.2145 ± 0.0035** | **0.1711 ± 0.0029** | 105 t/s | 1 of 4 |
| 28.21 GB | Xylolabs IQ2_XXS | 0.1331 ± 0.0019 | 0.8383 ± 0.0081 | 0.5261 ± 0.0061 | | |
| 29.83 GB | **WICK-2-R, ours** | **0.1143 ± 0.0015** | **0.1997 ± 0.0033** | **0.1596 ± 0.0028** | 89 t/s | 0 of 4 |
| 33.99 GB | **WICK-34GB-R, ours** | **0.0709 ± 0.0010** | **0.1438 ± 0.0026** | **0.1084 ± 0.0020** | 86 t/s | 1 of 4 |
| 39.99 GB | **WICK-40GB-R, ours** | **0.0322 ± 0.0005** | **0.0760 ± 0.0016** | **0.0573 ± 0.0013** | 84 t/s | 0 of 4 |
| 41.38 GB | Xylolabs IQ3_XXS | 0.0372 ± 0.0006 | 0.0793 ± 0.0016 | 0.0604 ± 0.0012 | | |
| 41.40 GB | Unsloth UD-IQ3_XXS | 0.0509 ± 0.0009 | 0.0887 ± 0.0017 | 0.0615 ± 0.0014 | | |
| 45.92 GB | **WICK-46GB-R, ours** | **0.0187 ± 0.0003** | **0.0478 ± 0.0011** | **0.0347 ± 0.0008** | 90 t/s | 0 of 4 |

- **At 2 bits, smaller and closer than Xylolabs' file.** The 27.32 GB file is 0.9 GB smaller and drifts 4%, 74% and 67% less. It is 0.6 GB bigger than Unsloth's and drifts 51%, 36% and 30% less.
- **At 3 bits, 1.4 GB smaller and a little closer.** The 39.99 GB file drifts 13%, 4% and 5% less than Xylolabs' and 37%, 14% and 7% less than Unsloth's. The leads on code over Xylolabs are only just past the error.
- **Where the 27.32 GB file saves its space.** Its experts are the same as in the 29.83 GB file. The parts outside the experts went from Q8_0 to Q5_K, IQ4_XS and, for the token table, IQ3_XXS. That saves 2.5 GB for 12%, 7% and 7% more drift. It also
  writes 18% faster.
- **It was picked on these texts.** We made three such mixes, and this is the smallest that beat Xylolabs' file on all three. So its 4% lead on Wikipedia may be partly luck.
- **At 40 GB, no plan was needed.** Every expert is at IQ3_XXS. On the first tests a planned mix of 41.4 GB came out about level (0.0313 and 0.0391, against 0.0287 and 0.0395), so we kept the smaller file. A plain file with the same types scored 0.0895 and 0.0830 there, so
  our rounding took off 68% and 52%.
- **Loops.** Every size got 10 of 10 short questions right. The 27.32 and 33.99 GB files each got stuck repeating themselves in 1 of 4 long replies.
- **Speeds** were timed in turns on one A100, against each other and not against plain files. We did not time the rival files.
- **Rival files near our other sizes** came later, in section 5.11.
- **The plans, scripts and raw scores** of these sizes are in [the repository](https://github.com/MouseWurX/WickTrim/tree/main/runs/nemochonk-sizes).

### 5.10 Glimmer 1.5 30B again: better on code, still behind on plain English

*Sections 5.13 and 5.14 have the files that replaced this one on 24 December.*

Xylolabs' file beat ours at the same size, so we looked for the reason, planned again and replaced the file.

**The prices were wrong inside the layers too.** Our correction set one factor for a whole layer. This time we squeezed attention and feed-forward parts apart, each in the front, middle and back third of the model, and scored each on both first tests. On wikitext, attention in the
front third cost 0.44 of what our prices said, and feed-forward in the middle third 1.62 times. That matches how Xylolabs spend their bytes: more on feed-forward, less on attention.

| 11.5 GB, llama.cpp's rounding | Wiki KLD | Code KLD |
|---|---|---|
| our first plan | 0.0802 ± 0.0012 | 0.0556 ± 0.0013 |
| Xylolabs' types | 0.0752 ± 0.0011 | 0.0529 ± 0.0012 |
| **our new plan** | **0.0689 ± 0.0010** | **0.0465 ± 0.0011** |

Both of these tests helped to price and pick the new plan, so they flatter it. The fresh texts below did not.

**Three sizes, then rounding.** We made 11.5, 12.4 and 14.1 GB files with the new prices. On the first tests the rounding took 21% to 24% off code. On wikitext it added 3% at 11.5 GB, and took off 2% and 8% at the other two.

**Forward tune helped here.** It is the step of section 6.2. On its own text two of three rounds lowered drift. On the fresh texts it took 11% off Wikipedia, 2% off C code and 4% off other code, with the same bytes and the same speed. The two code gains are within the error. We had set the rule beforehand: keep it only if all three fresh scores fell.

| Fresh text (section 5.8) | Download | Wikipedia | C code | Other code |
|---|---|---|---|---|
| Xylolabs IQ2_XS | 11.48 GB | **0.0850 ± 0.0013** | 0.0928 ± 0.0019 | 0.1006 ± 0.0018 |
| **WICK-3-RT, ours, released then** | 11.50 GB | 0.0975 ± 0.0017 | **0.0720 ± 0.0017** | **0.0910 ± 0.0018** |
| the same before forward tune | 11.50 GB | 0.1090 ± 0.0018 | 0.0735 ± 0.0017 | 0.0943 ± 0.0018 |
| WICK-3-R, the file it replaced | 11.50 GB | 0.1006 ± 0.0016 | 0.1015 ± 0.0021 | 0.1171 ± 0.0022 |
| ISTA DASLab IQ3_S | 13.44 GB | 0.1067 ± 0.0018 | 0.1106 ± 0.0024 | 0.1277 ± 0.0024 |
| Xylolabs IQ3_XXS | 12.42 GB | **0.0562 ± 0.0009** | 0.0656 ± 0.0015 | 0.0670 ± 0.0013 |
| ours, not released | 12.42 GB | 0.0747 ± 0.0014 | **0.0515 ± 0.0013** | **0.0662 ± 0.0014** |
| Xylolabs Q3_K_XL | 14.10 GB | **0.0308 ± 0.0006** | 0.0351 ± 0.0010 | 0.0384 ± 0.0008 |
| ours, not released | 14.10 GB | 0.0344 ± 0.0007 | **0.0263 ± 0.0008** | **0.0321 ± 0.0007** |

- **Xylolabs' file is still better on plain English.** Ours drifts 15% more on Wikipedia at 11.5 GB, 33% more at 12.4 GB and 11% more at 14.1 GB.
- **Ours is better on code.** It drifts 22%, 22% and 25% less on C code, and 10%, 1% and 17% less on other code. The 1% is within the error.
- **Against the file it replaced:** 29% and 22% less drift on code, and level on Wikipedia.
- **With ISTA DASLab's IQ3_S, the same room on the card:** ours drifts 9%, 35% and 29% less.
- **It answers.** The released file got 10 of 10 short questions right and none of its 4 long replies looped. Before forward tune it wrote at 106% of stock's speed, and forward tune left the speed as it was.
- **Why Wikipedia lags: the rounding, not the plan.** We gave both makers' type choices llama.cpp's ordinary rounding. On that footing our plan drifts 4%, 10% and 7% less than Xylolabs' on the three fresh texts. Our rounding then added 19% on Wikipedia, and theirs took off 11%. A third of the text we rounded with was C and C++.
- **More varied text did not fix it.** On three layers alone, a general text beat the old one by 9% on Wikipedia. So we started the whole file again, with a coder text that did as well on those layers. After a quarter of the layers it was level with the old rounding on Wikipedia (0.0914 and 0.0911, against 0.0918 with ordinary rounding), and we stopped.
  The old rounding had not yet done its harm at that point either. So the loss comes from the other layers or from how they add up, and we do not know which.
- **The other two sizes stayed on hold** that day. The 14.1 GB one was released on 24 December (section 5.13).
- **The plan, scripts and raw scores** are in [the repository](https://github.com/MouseWurX/WickTrim/tree/main/runs/glimmer-tuned), with [the forward tune step](https://github.com/MouseWurX/WickTrim/blob/main/src/wicktrim/scripts/forward_tune.py).

**Fourteen languages.** We scored the released file and Xylolabs' on one public project per language, 8 pieces of 2,048 tokens each (7 for CUDA). "Clear" means the gap is outside the 95% range of the piece by piece difference. With 14 comparisons and small samples, one clear row
alone means little.

| Language | Ours | Xylolabs IQ2_XS | Difference |
|---|---|---|---|
| Bash | 0.0299 | 0.0406 | 26% less, clear |
| C++ | 0.0607 | 0.0776 | 22% less, clear |
| Rust | 0.0628 | 0.0795 | 21% less, clear |
| C# | 0.0498 | 0.0613 | 19% less, clear |
| CUDA | 0.0471 | 0.0579 | 19% less |
| TypeScript | 0.0539 | 0.0645 | 16% less, clear |
| C | 0.0687 | 0.0804 | 15% less |
| PowerShell | 0.0488 | 0.0570 | 14% less, clear |
| Go | 0.1123 | 0.1257 | 11% less, clear |
| SQL | 0.0252 | 0.0284 | 11% less, clear |
| JavaScript | 0.0399 | 0.0439 | 9% less |
| Python | 0.0846 | 0.0917 | 8% less, clear |
| Java | 0.0370 | 0.0400 | 7% less |
| HTML and CSS | 0.0951 | 0.0898 | 6% more |

Ours drifts less in 13 of 14, clearly in 9. Over all 14 together it is 13% less (0.0584 ± 0.0009 against 0.0671 ± 0.0008).

### 5.11 Glimmer and NemoChonk beside every maker we know of

We scored our released files, both GSQ-RCO makers, Unsloth's files and Xylolabs' regular files on the three fresh texts of section 5.8. The regular files use llama.cpp's types, but Xylolabs chose the mix themselves. They do not say how they round. On the one Glimmer file we checked, it was not plain llama.cpp rounding. So these are not llama.cpp's own recipe. We called them that here until 24 December, and that was wrong. The stock files in section 5.2 do follow llama.cpp's recipe, and we have not scored those on fresh text yet.
A file from the earlier runs was scored again for each model and gave the same numbers, so these tables join up with sections 5.8 to 5.10. Margins are 1% to 6% of each score.

![Figure 16. Glimmer 1.5 30B on fresh Wikipedia text, by the graphics memory each file fills. Each maker's files are joined up.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-fresh-wiki.svg)

| file | download | graphics memory | Wikipedia | C code | other code |
|---|---|---|---|---|---|
| ISTA DASLab IQ2_XS | 11.0 GB | 8.3 GB | 0.301 | 0.246 | 0.280 |
| ISTA DASLab IQ2_S | 11.8 GB | 9.1 GB | 0.234 | 0.212 | 0.228 |
| Xylolabs GSQ-RCO IQ2_XXS | 10.7 GB | 9.9 GB | 0.118 | 0.117 | 0.130 |
| ISTA DASLab IQ3_XXS | 12.6 GB | 9.9 GB | 0.169 | 0.163 | 0.189 |
| **ours, WICK-10.7GB-IQ2_XXS** | 10.7 GB | 10.1 GB | **0.108** | **0.084** | **0.091** |
| ours, the first WICK-10.7GB, since replaced | 10.7 GB | 10.1 GB | 0.113 | 0.098 | 0.111 |
| Unsloth UD-IQ2_XXS | 10.7 GB | 10.2 GB | 0.121 | 0.109 | 0.115 |
| Xylolabs IQ3_XXS | 11.1 GB | 10.4 GB | 0.105 | 0.158 | 0.164 |
| Xylolabs GSQ-RCO IQ2_XS | 11.5 GB | 10.7 GB | 0.085 | 0.093 | 0.101 |
| ours, WICK-3-RT-IQ3_XXS, since replaced | 11.5 GB | 10.7 GB | 0.097 | 0.072 | 0.091 |
| ISTA DASLab IQ3_S | 13.4 GB | 10.8 GB | 0.107 | 0.111 | 0.128 |
| **ours, WICK-11.5GB-IQ3_XXS** | 11.5 GB | 10.9 GB | **0.079** | **0.062** | **0.066** |
| ours, the first WICK-11.5GB, since replaced | 11.5 GB | 10.9 GB | 0.082 | 0.070 | 0.081 |
| Unsloth UD-IQ2_XS | 11.5 GB | 10.9 GB | 0.085 | 0.077 | 0.082 |
| Unsloth UD-IQ2_M | 12.3 GB | 11.5 GB | 0.078 | 0.075 | 0.081 |
| Xylolabs GSQ-RCO IQ3_XXS | 12.4 GB | 11.7 GB | 0.056 | 0.066 | 0.067 |
| Xylolabs IQ3_S | 12.5 GB | 11.8 GB | 0.060 | 0.090 | 0.098 |
| Xylolabs Q3_K_M | 13.7 GB | 13.0 GB | 0.038 | 0.060 | 0.065 |
| **ours, WICK-14.1GB-R-Q3_K_M** | 14.1 GB | 13.3 GB | **0.034** | **0.026** | **0.032** |
| Xylolabs GSQ-RCO Q3_K_XL | 14.1 GB | 13.3 GB | 0.031 | 0.035 | 0.038 |
| Unsloth UD-Q3_K_XL | 14.1 GB | 13.4 GB | 0.036 | 0.036 | 0.039 |
| Xylolabs IQ4_XS | 15.2 GB | 14.5 GB | 0.020 | 0.034 | 0.035 |
| **ours, WICK-4-R-IQ4_XS** | 15.3 GB | 14.5 GB | **0.024** | **0.031** | **0.034** |
| Unsloth UD-IQ4_XS | 15.7 GB | 15.0 GB | 0.024 | 0.024 | 0.025 |
| Xylolabs Q4_K_M | 16.9 GB | 16.0 GB | 0.013 | 0.021 | 0.021 |
| **ours, WICK-4-R-Q4_K_M** | 16.9 GB | 16.2 GB | **0.011** | **0.015** | **0.017** |
| Unsloth UD-Q5_K_M | 19.2 GB | 18.1 GB | 0.007 | 0.008 | 0.008 |
| Xylolabs Q5_K_M | 19.2 GB | 18.3 GB | 0.006 | 0.010 | 0.010 |
| **ours, WICK-5-R-Q5_K_M** | 19.8 GB | 18.9 GB | **0.005** | **0.006** | **0.006** |

Graphics memory is the download without the token table, which can stay in ordinary memory.

- **Our 10.7, 11.5 and 14.1 GB files** joined the table later on 24 December. Sections 5.13 and 5.14 cover them.
- **11.5 GB, the file this study scored: a loss, except on C code.** Unsloth's UD-IQ2_XS and Xylolabs' IQ2_XS both beat ours on Wikipedia, where ours drifts 15% more than either. On other code ours drifts 11% more than Unsloth's and 10% less than Xylolabs'. On C code it drifts 6% and 22% less. Unsloth's file takes 0.2 GB more on the card.
- **15.3 GB: a loss on Wikipedia to Xylolabs' regular file.** Xylolabs' regular IQ4_XS drifts 0.0203 there and ours 0.0238, 18% more. Ours is 10% lower on C code and level on other code. On the first test ours was 31% lower than our own stock file. That test helped to set the plan's prices, so this is the fairer score. Unsloth's UD-IQ4_XS takes 0.5 GB more, is level on Wikipedia, and ours drifts 31% and 38% more than it on code.
- **16.9 GB: a win.** 9%, 29% and 21% less drift than Xylolabs' regular Q4_K_M, for 0.2 GB more on the card.
- **19.8 GB: the closest file, and the biggest.** 26% to 42% less drift than Xylolabs' regular Q5_K_M and 26% to 35% less than Unsloth's, both 0.6 GB smaller.
- **At 12.4 GB** we have released nothing, and Xylolabs' GSQ-RCO file is the closest.

| file | download | Wikipedia | C code | other code |
|---|---|---|---|---|
| Unsloth UD-IQ2_XXS | 26.8 GB | 0.263 | 0.336 | 0.246 |
| **ours, WICK-27GB-R-IQ2_XXS** | 27.3 GB | **0.128** | **0.215** | **0.171** |
| Xylolabs GSQ-RCO IQ2_XXS | 28.2 GB | 0.133 | 0.838 | 0.526 |
| Xylolabs IQ2_XXS | 28.2 GB | 0.615 | 0.711 | 0.604 |
| **ours, WICK-2-R-IQ2_XXS** | 29.8 GB | **0.114** | **0.200** | **0.160** |
| Xylolabs GSQ-RCO IQ2_XS | 32.4 GB | 0.087 | 0.725 | 0.406 |
| **ours, WICK-34GB-R-IQ2_M** | 34.0 GB | **0.071** | **0.144** | **0.108** |
| Xylolabs GSQ-RCO IQ2_M | 37.0 GB | 0.056 | 0.517 | 0.294 |
| Unsloth UD-Q2_K_XL | 38.3 GB | 0.059 | 0.104 | 0.073 |
| **ours, WICK-40GB-R-IQ3_XXS** | 40.0 GB | **0.032** | **0.076** | **0.057** |
| Xylolabs IQ3_XXS | 40.6 GB | 0.096 | 0.196 | 0.145 |
| Xylolabs GSQ-RCO IQ3_XXS | 41.4 GB | 0.037 | 0.079 | 0.060 |
| Unsloth UD-IQ3_XXS | 41.4 GB | 0.051 | 0.089 | 0.061 |
| Xylolabs GSQ-RCO IQ3_S | 44.2 GB | 0.023 | 0.054 | 0.042 |
| **ours, WICK-46GB-R-IQ3_M** | 45.9 GB | **0.019** | **0.048** | **0.035** |
| Xylolabs GSQ-RCO Q3_K_XL | 49.8 GB | 0.008 | 0.015 | 0.012 |
| Unsloth UD-Q3_K_XL | 49.9 GB | 0.009 | 0.015 | 0.010 |

- **32 to 38 GB.** Xylolabs' GSQ-RCO IQ2_XS and IQ2_M do well on Wikipedia and badly on code, at 3 to 5 times the drift of our 34 GB file. Unsloth's 38.3 GB file has no such weak spot. Our 40.0 GB file drifts 46%, 27% and 21% less than it, for 1.7 GB more.
- **44 to 46 GB: close to a tie.** Our 45.9 GB file drifts 20%, 12% and 17% less than Xylolabs' IQ3_S, and is 1.7 GB bigger. The line between our own sizes puts us about level at theirs. That is an estimate, not a test.
- **50 GB: a clear loss.** Both rivals' Q3_K_XL files drift about half as much as our biggest file on Wikipedia and about a third as much on code. Ours is 4 GB smaller, and we have nothing nearer. Mistral's own release is 53.4 GB.

### 5.12 Qwen 4 beside every maker we know of

On 24 December we added Unsloth's files, Xylolabs' regular files and our Q5_K_M file to the comparison of section 5.6. It is the same test: wikitext-2 and llama.cpp's own code, with the same 8-bit word table in every file. Our plans used neither text. A file from the earlier run was scored again and gave the same numbers, so all of it is one test. The llama.cpp line is its own recipe with our joining matrices, from section 5.1. Those files used their own 4-bit word table, which adds about 0.003 at most.

![Figure 17. Qwen 4 35B on wikitext-2, by the graphics memory each file fills. Each maker's files are joined up. "Xylolabs other" is their regular files, not labelled GSQ-RCO.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen4-makers-wiki.svg)

![Figure 18. The same files on code.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen4-makers-code.svg)

| file | graphics memory | wikitext-2 | code |
|---|---|---|---|
| Unsloth UD-IQ2_XXS | 11.1 GB | 0.189 | 0.159 |
| ISTA DASLab IQ2_S | 11.9 GB | 0.206 | 0.210 |
| **ours, WICK-24GB-R-IQ2_M** | 11.9 GB | **0.181** | **0.201** |
| llama.cpp recipe, IQ2_M | 12.0 GB | 0.374 | 0.325 |
| Unsloth UD-IQ2_XS | 12.2 GB | 0.157 | 0.138 |
| Xylolabs GSQ-RCO IQ2_S | 12.5 GB | 0.178 | 0.184 |
| **ours, WICK-25GB-R-Q2_K** | 13.0 GB | **0.139** | **0.169** |
| ISTA DASLab Q2_K_XL | 13.0 GB | 0.154 | 0.165 |
| ISTA DASLab Q3_K_XXS | 13.0 GB | 0.196 | 0.213 |
| Unsloth UD-IQ2_S | 13.2 GB | 0.126 | 0.119 |
| llama.cpp recipe, Q2_K | 13.3 GB | 0.365 | 0.333 |
| Xylolabs GSQ-RCO Q2_K_XL | 13.6 GB | 0.140 | 0.147 |
| **ours, WICK-3-R-IQ3_XXS** | 14.0 GB | **0.107** | **0.131** |
| llama.cpp recipe, IQ3_XXS | 14.0 GB | 0.235 | 0.235 |
| ISTA DASLab IQ3_XXS | 14.0 GB | 0.117 | 0.128 |
| Unsloth UD-IQ2_M | 14.3 GB | 0.104 | 0.100 |
| Xylolabs GSQ-RCO IQ3_XXS | 14.6 GB | 0.105 | 0.117 |
| Xylolabs IQ2_M | 14.8 GB | 0.105 | 0.115 |
| **ours, WICK-27GB-R-IQ3_S** | 15.1 GB | **0.085** | **0.105** |
| ISTA DASLab IQ3_S | 15.1 GB | 0.094 | 0.107 |
| llama.cpp recipe, IQ3_S | 15.5 GB | 0.169 | 0.166 |
| Xylolabs GSQ-RCO IQ3_S | 15.7 GB | 0.085 | 0.094 |
| Xylolabs Q2_K | 15.8 GB | 0.089 | 0.104 |
| Unsloth UD-IQ3_XXS | 16.4 GB | 0.071 | 0.065 |
| Xylolabs IQ3_XXS | 16.9 GB | 0.071 | 0.068 |
| llama.cpp recipe, Q3_K_M | 17.0 GB | 0.148 | 0.151 |
| **ours, WICK-29GB-R-Q3_K_M** | 17.3 GB | **0.057** | **0.068** |
| ISTA DASLab Q3_K_XL | 17.3 GB | 0.070 | 0.083 |
| Unsloth UD-IQ3_S | 17.4 GB | 0.060 | 0.061 |
| Xylolabs IQ3_S | 17.9 GB | 0.059 | 0.066 |
| **ours, WICK-4-R-IQ4_XS** | 18.9 GB | **0.046** | **0.053** |
| llama.cpp recipe, IQ4_XS | 18.9 GB | 0.087 | 0.088 |
| Xylolabs Q3_K_M | 19.0 GB | 0.050 | 0.053 |
| ISTA DASLab Q4_K_S | 19.4 GB | 0.044 | 0.051 |
| Unsloth UD-IQ4_XS | 19.6 GB | 0.048 | 0.048 |
| Xylolabs IQ4_XS | 20.1 GB | 0.045 | 0.050 |
| llama.cpp recipe, Q4_K_M | 21.1 GB | 0.075 | 0.078 |
| **ours, WICK-4-R-Q4_K_M** | 21.4 GB | **0.034** | **0.038** |
| Unsloth UD-Q4_K_M | 22.7 GB | 0.034 | 0.035 |
| Xylolabs Q4_K_M | 23.3 GB | 0.032 | 0.035 |
| **ours, WICK-5-R-Q5_K_M** | 24.8 GB | **0.029** | **0.030** |
| llama.cpp recipe, Q5_K_M | 24.8 GB | 0.041 | 0.046 |
| Xylolabs Q5_K_M | 26.5 GB | 0.025 | 0.026 |

Graphics memory here is the model part without the token table and the draft layer, which can stay in ordinary memory. Margins are 1% to 3% of each score.

- **On wikitext, ours is the closest for its size.** No file that takes the same room on the card or less drifts less than ours, at any of our eight sizes. The same holds if files are ordered by the size of the model part.
- **On code, smaller Unsloth files beat our five smallest.** Ours drift 26%, 22%, 11%, 6% and 5% more than Unsloth files that take 0.7 to 0.9 GB less. The last gap is only just past the error. On wikitext ours drift 4% to 20% less than those same files.
- **At 12 and 13 GB, a little more room favours Unsloth on both texts.** UD-IQ2_XS takes 0.2 GB more than our smallest file, and UD-IQ2_S 0.3 GB more than our second. Ours drift 16% and 10% more on wikitext, and 46% and 42% more on code.
- **At 17 GB:** ours drifts 4% less than UD-IQ3_S on wikitext and 12% more on code, for 0.2 GB less.
- **From 19 GB up, ours is the closest for its size on both texts.** At 19 GB it drifts 8% less than Xylolabs' regular Q3_K_M on wikitext and is level on code. The next Unsloth file, 0.6 GB bigger, drifts 6% more on wikitext and 8% less on code. ISTA DASLab's Q4_K_S, 0.5 GB bigger, is slightly ahead of ours on both.
- **At our two biggest sizes** nobody has a file of the same size. The next ones up take 1.4 to 1.9 GB more and drift 5% to 15% less, except that Unsloth's Q4_K_M is level with ours on wikitext.
- **We do not know why code lags.** The prices came from our own job text, and we have not tested whether the prices, the types or the rounding cause it.

### 5.13 Glimmer a third time: new plans and a bigger importance matrix

*The 10.7 and 11.5 GB files in this section were replaced later the same day. Section 5.14 has the new ones.*

On 24 December we planned three sizes again and made them with llama.cpp's ordinary rounding. There is no learned rounding and no forward tune in this test. The scores are on the fresh texts of section 5.8, and the full model scored the same as in the earlier runs, so they join up with section 5.11.

**What changed.** The new plans keep the token table at Q3_K and the output layer at IQ3_S, as Unsloth's files do. That frees 0.53 GB for the rest of the model. On its own, with nothing else changed, it added 12%, 7% and 8% to the drift. We then built a bigger importance matrix, from 393,000 tokens against 131,000 before, that covers the output layer too.

| 11.5 GB, ordinary rounding | Wikipedia | C code | Other code |
|---|---|---|---|
| our plan of section 5.10, first matrix | 0.0918 ± 0.0014 | 0.0869 ± 0.0019 | 0.0972 ± 0.0018 |
| the new plan, first matrix | 0.0861 ± 0.0013 | 0.0759 ± 0.0017 | 0.0859 ± 0.0016 |
| the new plan, Unsloth's matrix | 0.0855 ± 0.0013 | 0.0725 ± 0.0016 | 0.0808 ± 0.0015 |
| **the new plan, our bigger matrix, released then** | **0.0818 ± 0.0013** | **0.0701 ± 0.0015** | **0.0809 ± 0.0015** |
| Unsloth's types, our first matrix | 0.0998 ± 0.0014 | 0.0929 ± 0.0019 | 0.1026 ± 0.0018 |
| Unsloth UD-IQ2_XS, their file | 0.0851 | 0.0769 | 0.0820 |

**The files released from this study, beside the ones nearest in size:**

| File | Download | Wikipedia | C code | Other code |
|---|---|---|---|---|
| **WICK-10.7GB, ours** | 10.67 GB | **0.1125** | **0.0980** | **0.1113** |
| Unsloth UD-IQ2_XXS | 10.74 GB | 0.1211 | 0.1086 | 0.1154 |
| Xylolabs GSQ-RCO IQ2_XXS | 10.67 GB | 0.1181 | 0.1169 | 0.1304 |
| **WICK-11.5GB, ours** | 11.50 GB | **0.0818** | **0.0701** | **0.0809** |
| Unsloth UD-IQ2_XS | 11.51 GB | 0.0851 | 0.0769 | 0.0820 |
| Xylolabs GSQ-RCO IQ2_XS | 11.48 GB | 0.0850 | 0.0928 | 0.1006 |
| **WICK-14.1GB-R, ours** | 14.10 GB | 0.0344 | **0.0263** | **0.0321** |
| Unsloth UD-Q3_K_XL | 14.12 GB | 0.0365 | 0.0361 | 0.0393 |
| Xylolabs GSQ-RCO Q3_K_XL | 14.10 GB | **0.0308** | 0.0351 | 0.0384 |

- **10.7 GB: the closest file of its size.** It drifts 7%, 10% and 4% less than Unsloth's, and 5%, 16% and 15% less than Xylolabs'. The 4% is within the error.
- **11.5 GB: the closest, by a little.** It drifts 4%, 9% and 1% less than Unsloth's. The 4% is borderline and the 1% is a tie. On average it is 4.6% ± 2.1% less. Against Xylolabs' it is 4%, 24% and 20% less.
- **It replaces the file of section 5.10.** Wikipedia drift is 16% lower and other code 11% lower, with C code level. A better plan with ordinary rounding beat the older plan with learned rounding and forward tune.
- **14.1 GB: a split.** This is the file made for section 5.10, with the older plan and our learned rounding. The new plan at this size drifted the same on average (0.0310 against 0.0309), so we kept what we had. It drifts 11% more than Xylolabs' on Wikipedia, and 25% and 17% less on code.
- **How the files were picked.** No plan, price or matrix read the fresh texts, but we chose between versions by their scores on them. Small leads may be partly luck. The prices were tuned with the two first tests, so we give no scores on those for these files.
- **They answer.** Each got 10 of 10 short questions right, and none of their long replies looped. The 10.7 and 11.5 GB files write at 103% and 104% of the speed of stock IQ3_XXS, and the 14.1 GB one at 98% of stock Q3_K_M.
- **The planner is still too hopeful.** The files drifted a median of 18% more than it forecast.
- **What is left of Unsloth's lead.** With their types and our first matrix, drift was 17% to 25% above their own file. Their matrix explains only part of that. The rest is probably how they round, which we have not confirmed. Our own rounding on the same plans closed the gap (section 5.14).
- **Home cards:** none of the three has run on a 12 or 16 GB card yet.

### 5.14 Glimmer a fourth time: learned rounding, stretched half-way back

The 10.7 and 11.5 GB files of section 5.13 had good plans and ordinary rounding. In section 5.10 our learned rounding had helped code and hurt Wikipedia. This time we looked at why, and then rounded these two files as well.

**What the rounding does to a row.** Our learned rounding looks for the smallest error on the inputs it has seen. At 2 and 3 bits that leaves each row of weights shorter than the full model's row: 10% to 12% shorter with IQ2_XXS, 8% to 9% with IQ2_XS, about 3% with IQ3_XXS and 14% with Q2_0. From 4 bits up it is under 1%. This is not a bug. Measured the way the rounding weighs error, each matrix we checked on Qwen3-0.6B was already at its best length, and stretching a single matrix always added error to it.

**Stretching finished files.** A row's length can be put back by changing only the block scales, so the size, types and speed stay the same. We stretched 18 finished files all the way back to full length. Glimmer and NemoChonk were scored on the fresh texts, and Qwen 4 and Cascade on our first two tests.

| Model | Files | Average drift after the stretch |
|---|---|---|
| Glimmer 1.5 30B, 11.5 GB of section 5.10, before forward tune | 1 | **12% less** (Wikipedia 21%, C code 3%, other code 9%) |
| Glimmer 1.5 30B, 14.1 GB | 1 | level |
| Glimmer 1.5 30B, 10.7 and 11.5 GB with ordinary rounding | 2 | level |
| NemoChonk 95B, 27.3, 29.8 and 34 GB | 3 | 1% less |
| NemoChonk 95B, 40 and 46 GB | 2 | level |
| Qwen 4 35B, 24.1, 25.1, 26.1 and 27.2 GB | 4 | **4% to 10% more** |
| Qwen 4 35B, 29.4 GB | 1 | level |
| Cascade 3 30B, 14.3, 15.2, 16 and 17 GB | 4 | **25% to 37% more** |

So this is not a step to use everywhere. It clearly helped one file out of 18, and it did real harm on Cascade. We do not know why Glimmer differs, and we released none of these.

**The new files.** We rounded both plans of section 5.13 with 328,000 tokens of prose and code in 14 programming languages. After a quarter of the layers we scored three choices: no stretch, half and full. Half and full came out level (0.0741 and 0.0742 on average, against 0.0749 for none), and we used half on the finished files.

| File | Wikipedia | C code | Other code | Average |
|---|---|---|---|---|
| 11.5 GB, ordinary rounding (section 5.13) | 0.0818 ± 0.0013 | 0.0701 ± 0.0015 | 0.0809 ± 0.0015 | 0.0776 |
| 11.5 GB, our rounding, no stretch | 0.0910 ± 0.0016 | 0.0646 ± 0.0015 | 0.0703 ± 0.0015 | 0.0753 |
| **11.5 GB, our rounding, half stretch, released** | **0.0791 ± 0.0014** | **0.0623 ± 0.0015** | **0.0659 ± 0.0013** | **0.0691** |
| Unsloth UD-IQ2_XS, 11.51 GB | 0.0851 | 0.0769 | 0.0820 | 0.0813 |
| Xylolabs GSQ-RCO IQ2_XS, 11.48 GB | 0.0850 | 0.0928 | 0.1006 | 0.0928 |
| 10.7 GB, ordinary rounding (section 5.13) | 0.1125 ± 0.0016 | 0.0980 ± 0.0020 | 0.1113 ± 0.0020 | 0.1073 |
| 10.7 GB, our rounding, no stretch | 0.1267 ± 0.0020 | 0.0870 ± 0.0020 | 0.0952 ± 0.0018 | 0.1030 |
| **10.7 GB, our rounding, half stretch, released** | **0.1083 ± 0.0018** | **0.0845 ± 0.0020** | **0.0910 ± 0.0018** | **0.0946** |
| Unsloth UD-IQ2_XXS, 10.74 GB | 0.1211 | 0.1086 | 0.1154 | 0.1150 |
| Xylolabs GSQ-RCO IQ2_XXS, 10.67 GB | 0.1181 | 0.1169 | 0.1304 | 0.1218 |

- **Both are the closest files of their size.** On average they drift 15% and 18% less than Unsloth's, and 26% and 22% less than Xylolabs', at 11.5 and 10.7 GB.
- **The gain is on code.** Against the files they replace, the 11.5 GB one drifts 11% and 19% less on C and other code, and the 10.7 GB one 14% and 18% less. Wikipedia drift is 3% and 4% lower, which is within the error, so we call it level.
- **At 11.5 GB, Wikipedia is also level with Unsloth's.** The difference is 7% in our favour, but it varies too much from piece to piece to count. Every other lead over the two makers is clear.
- **Without the stretch, the rounding fails again.** It adds 11% and 13% to the Wikipedia drift, much as in section 5.10. With it, that loss is gone and code improves a little more.
- **A quarter of the layers can't settle the stretch.** The three choices were almost level there, yet on the finished files half against none was worth 8%. We have not tried the full stretch on the finished files, so half may not be the best.
- **How they were picked.** The stretch was chosen by scores on these same three texts, from three choices, and the plans were chosen by them too. The leads on code are far bigger than that choice could explain, but small differences may be partly luck.
- **They answer.** Both got 10 of 10 short questions right, and none of their long replies looped.
- **Speed was not timed again.** The files of section 5.13 have the same sizes and types, and wrote at 104% and 103% of the speed of stock IQ3_XXS.
- **Names.** They kept the names of the files they replaced, so they have no R although they use our learned rounding.
- **Home cards:** neither has run on a 12 or 16 GB card yet.

## 6. What each part adds

Here we change or leave out one part of the method at a time, to see what that part is worth. Papers call these ablation studies. That is a different thing from an
"abliterated" model or Lamplight's live ablation, which both turn down a model's refusals. Nothing in this section does that.

### 6.1 Learned rounding

**One type at a time.** Four of Qwen3-0.6B's 28 layers were squeezed to one type, the rest kept at Q8_0, on a short held-out
wikitext test. Both columns have the same bytes.

| Type | llama.cpp rounding | Our rounding | Less drift |
|---|---|---|---|
| Q2_0 | 2.199 | **0.157** | 93% |
| IQ2_XXS | 0.273 | **0.138** | 49% |
| IQ3_XXS | 0.071 | **0.041** | 42% |
| MXFP4 | 0.0375 | **0.0207** | 45% |
| IQ4_XS, Q8_0's own drift taken off | 0.0132 | **0.0075** | 43% |
| Q4_K, same | 0.0107 | **0.0075** | 30% |
| Q5_K, same | 0.0034 | **0.0024** | 29% |
| Q6_K, same | 0.0016 | **0.0011** | 31% |

Q2_0 gains most because llama.cpp's writer sets each block's scale from its largest weight, which leaves one of the
four codes unused.

**Gains at full size depend on the type.** On Qwen 4 the rounding halved the error it was minimising (to 0.52 of what it was), yet
wikitext drift fell by only 10%. On Glimmer the error fell to 0.65 and drift by 15%. Part of the reason is overfitting to
the text it read. On one matrix of Qwen3-0.6B, with 4 words read per column, the error fell to 0.25 on that text but only
to 0.42 on new text. On Cascade, where the rounding works on Q2_0, the gain held: the file's wikitext drift fell by 79% and
its code drift by 82%. On Qwen's own Qwen 4, the error fell to between 0.67 and 0.70 at all four sizes, and wikitext drift by 12%, 9%, 8% and 6%
from the smallest file to the largest. On Cascade's three bigger files it fell to 0.63 with MXFP4, 0.73 with IQ4_NL and 0.72 with Q5_0, and wikitext drift by 30%, 9% and 2%. On Glimmer's three later sizes the error fell to about 0.66, and wikitext drift by 21%, 24% and 22%. In its faster IQ4_XS file it fell to 0.65, and drift by 27%.

**Damping helps.** Damping tells the search to trust its statistics less. On the same matrix, new-text error against stock
was 0.42 at damping 0.01, **0.37 at 0.3** and 0.40 at 1.0. Reading twice the text at 0.01 gave 0.40. Qwen 4's file was made at
0.01; the default is now 0.3. One matrix is a small test.

**What each step is worth**, on wikitext. The Qwen 4 rows are the first version, before the joining matrices changed:

| Model | Same-size baseline | Plan | Plan and rounding |
|---|---|---|---|
| Qwen 4 35B, IQ3_XXS | 0.2658 | 0.1818 (32% less) | 0.1600 (40% less) |
| Qwen 4 35B, IQ4_XS | 0.0978 | 0.0690 (29% less) | 0.0626 (36% less) |
| Qwen 4 35B, Q4_K_M | 0.0822 | 0.0530 (35% less) | 0.0489 (41% less) |
| Qwen 4 35B, Q5_K_M | 0.0442 | 0.0367 (17% less) | 0.0345 (22% less) |
| Qwen 4 35B Uncensored | 0.2675 | 0.1797 (33% less) | 0.1624 (39% less) |
| Glimmer 1.5 30B, IQ3_XXS | 0.1053 | 0.0802 (24% less) | 0.0683 (35% less) |
| Glimmer 1.5 30B, IQ3_XXS, new plan (section 5.10) | 0.1073 | 0.0689 (36% less) | 0.0710 (34% less) |
| Glimmer 1.5 30B, IQ4_XS, first plan, not released | 0.0219 | 0.0174 (20% less) | 0.0138 (37% less) |
| Glimmer 1.5 30B, IQ4_XS, faster plan | 0.0221 | 0.0210 (5% less) | 0.0153 (31% less) |
| Glimmer 1.5 30B, Q4_K_M | 0.0169 | 0.0107 (37% less) | 0.0081 (52% less) |
| Glimmer 1.5 30B, Q5_K_M | 0.0052 | 0.0042 (19% less) | 0.0033 (37% less) |
| NemoChonk 95B, 29.8 GB, against a 28.7 GB plain mix | 0.5854 | 0.4651 (21% less) | 0.0944 (84% less) |
| NemoChonk 95B, 40.0 GB, every expert at IQ3_XXS | 0.0895 | no plan | 0.0287 (68% less) |
| Cascade 3 30B, 14 GB, against a plain mix | 0.5716 | 0.5965 (4% more) | 0.1246 (78% less) |
| Cascade 3 30B, 18 GB, stock's types | 0.0747 | no plan | 0.0526 (30% less) |
| Cascade 3 30B, 18.9 GB, IQ4_NL experts | 0.0403 | no plan | 0.0366 (9% less) |
| Cascade 3 30B, 22.6 GB, stock's types | 0.0320 | no plan | 0.0315 (2% less) |

### 6.2 Forward tune

After a squeeze, some channels come out a little too loud or too quiet. Forward tune, after the FWSP paper, corrects them
by editing the norm scales, using forward passes only.

| File | Before | After | Outcome |
|---|---|---|---|
| Qwen3.5 4B, stock IQ2_XXS, wikitext | 0.5585 | **0.5346** | 4% better |
| the same file, held-out tool text | 1.1207 | **1.0309** | 8% better |
| Qwen 4, WICK-3, plain text | 0.1832 | 0.1832 | no gain |
| Qwen 4, WICK-4, wikitext | 0.0661 | 0.0662 | no gain |
| Glimmer, remade 11.5 GB file, fresh Wikipedia text | 0.1090 | **0.0975** | 11% better |
| the same file, fresh C code | 0.0735 | 0.0720 | 2% better, within the error |

It helped a rough 2-bit stock file and our remade Glimmer file, and did nothing for the two Qwen 4 files. On the 4B, gains levelled off after three rounds. Tuning on job text instead of
general text won back about the same on jobs and nothing on wikitext. One file we released used it, Glimmer's WICK-3-RT, which has since been replaced (sections 5.13 and 5.14).

### 6.3 Two-layer trials

Before a full run, a cheap trial plans only two layers and copies everything else from the stock file. Both trials of the plain
planner tied stock: 0.3044 against 0.3030 on Qwen 4, and 0.1228 against 0.1229 on Glimmer. A trial checks that the pipeline works.
With two layers changed it says almost nothing about quality, and Glimmer's tie did not warn us that the full plan would fail.

### 6.4 Where the prices come from: calculation or real tests

Every released file was planned from calculated prices, corrected at most in part (section 3.5). Here we ask what real tests are worth, on two models small enough to test in
full. The calculation in this section is a simpler one than ours: the rounding error of each part, weighed by the importance matrix. It leaves out the output side of section 3.3, so it says
nothing direct about our Masked Job Fisher, which we have not put through this comparison. Drift is averaged over six kinds of text no plan had read: Wikipedia, code, medicine, science, math and tool calls. Averages here are geometric means over the pieces of text. The files in this section have ordinary rounding, and our own reader scored them. We also wrote
four of the Qwen3-0.6B files out as GGUF and scored them in Lamplight, at 234 and 282 MB. They came out in the same order.

**Qwen3-0.6B, all 197 parts.** We planned a file at the exact size of each of six Unsloth files, with each part's price coming from a different source, and scored each on 30 pieces of text.

| Size | Unsloth's file | Every part tested at every type | One test a part | Calculated, no tests |
|---|---|---|---|---|
| 215 MB | 6.32 | **0.672** | 0.703 | 0.795 |
| 234 MB | 2.15 | **0.434** | 0.446 | 0.475 |
| 282 MB | 0.518 | **0.178** | 0.181 | 0.207 |
| 302 MB | 0.592 | 0.125 | **0.123** | 0.156 |
| 357 MB | 0.149 | **0.049** | 0.050 | 0.071 |
| 405 MB | 0.0445 | **0.0228** | 0.0233 | 0.0383 |

- **One real test of each part is most of the gain.** It costs 1.9% more drift than testing everything (range 0.9% to 2.9%). Here 28 parts and the word table were tested at every type, and every
  other part once. The missing types are filled in from the pattern of those 28. The simple calculation costs 28.9% more (27.3% to 30.5%).
- **Testing four layers and assuming the rest costs 7.4%** (6.3% to 8.4%). That is the nearest thing here to how our large models were corrected, though their starting prices came from our own formula.
- **Read more than one kind of text.** Plans read only on Wikipedia drift 5% more on code. Plans read only on code drift 5% more on Wikipedia.
- **The lead is the plan, not the rounding.** Unsloth's types with our ordinary rounding land within 2% of their files on average.
- **"Every type" means 13 of the 24.** We dropped the others after seeing this model's tests.

**Granite 1B, the 72 expert matrices only.** The rest of the model stayed at full size. Four types were on offer, at four budgets from 2.06 to 3.6 bits a weight, scored on 16 pieces of text. Two of the budgets also
fit a plain file with every expert matrix at one type.

| How the file was planned | Against the plain IQ2_XXS file, 2.06 bits | Against the plain IQ3_XXS file, 3.06 bits |
|---|---|---|
| Every part tested at every type | **3.6% more** (1.6 to 5.4) | **2.0% more** (0.2 to 3.8) |
| One test a part | 7.3% more (5.0 to 9.7) | 2.0% more (0.2 to 3.8) |
| Every part tested, averaged with prices from a squeezed model | 1.1% less (2.9 less to 0.7 more) | 5.1% more (2.8 to 7.4) |

- **The plan lost.** With every test made, it drifted 2.8% more than the plain file on average (1.9% to 3.6%). None of the other ways of planning we tried clearly beat the plain file at either size.
- **Why, most likely.** Only the experts could change, with four types to choose from, so there was little to win. We have not tested that explanation. From now on a plain file belongs among the rivals wherever one fits the budget.

**What added little.**

- **Prices read from a model that is already squeezed.** Here the whole model starts at a low type and one part moves. Averaged into the prices, this did nothing on Qwen3-0.6B (0.1% less drift, within the error). On Granite it took off 3.8% at 2.06 and 2.5 bits and added
  2.1% at 3.06 and 3.6 bits.
- **Learning from whole files.** On Qwen3-0.6B the forecasts of 16 files kept aside missed by about 8%. One shared correction for size cut that to about 4%. Correcting each part on its own made it worse, about 5%.
- **Picking the best of eight files.** On 8 short pieces of text the pick looked up to 8% better. On 30 fresh ones it was 0.3% better, within the error.

These are one dense model and one expert model, both small. No large model has been planned this way, and what it would gain there is unproven in our lab, as we have yet to test.

## 7. Cutting experts or lowering bits

### 7.1 Keep, cut or fold: Qwen3.6 35B

With a fixed number of bytes for experts, is it better to keep all 256 at 2 bits, or half of them at 4 bits? Everything else
stayed at Q8_0. The reference is the full Q8_0 file, on 8 December.

| Experts | Expert bytes | Wiki KLD | KLD on lesson chats |
|---|---|---|---|
| **All 256 at IQ2_XXS** | 8.57 GB | **0.181** | **0.411** |
| Busiest 128 at IQ4_XS, the rest cut | 8.77 GB | 0.511 | 0.527 |
| 128 folded into their nearest kept expert, at IQ4_XS | 8.77 GB | 0.788 | 0.786 |
| Busiest 128 at Q8_0, the rest cut | 17.54 GB | 0.506 | 0.517 |
| 128 folded, at Q8_0 | 17.54 GB | 0.782 | 0.773 |
| All 256 at IQ4_XS | 17.54 GB | 0.017 | 0.123 |

- **Cutting half the experts nearly tripled the drift**, and folding was worse still.
- **More bits did not rescue the cut.** Going from 4 to 8 bits on the kept experts changed almost nothing, so the damage comes from
  the missing experts.
- **The cost of 2 bits** was prompt reading, 42% slower than with the cut file. Writing speed was about the same.

So a cut has to be small and has to earn its place. This agrees with REAP's finding that removing experts beats merging them.

### 7.2 What the planner would cut: Inkling 2 Mini

These are the planner's own estimates from a trial on 30 November. **Nothing here was measured on text.**

At a 2-bit budget, the planner preferred keeping 115 of 128 experts and spending the saved bytes on more bits (0.00055)
over keeping all 128 (0.00065). Keeping 102 was worse. The cut was recorded but never built, so whether a cut of about 10% beats no cut
is unproven in our lab, as we have yet to test.

## 8. Earlier studies that shaped the method

WickTrim used trellis codes until 21 December. These studies are kept because they explain today's design. Files with
trellis codes run only on our engine.

### 8.1 Mixed types and better rounding (24 to 27 November)

These used our own 60% expert cut of Qwen3.8-Flash-Next, with KLD measured against its Q8_0 file.

| File | Size | KLD | Same top word |
|---|---|---|---|
| stock IQ2_XXS | 50.30 GB | 2.437 | 43.1% |
| mixed types | 51.93 GB | 1.016 | 63.4% |
| stock IQ2_M | 53.56 GB | 1.336 | 57.2% |
| mixed types, GPTQ rounding on one part | 51.93 GB | **0.590** | 72.5% |
| mixed types, GSQ-style learned rounding on most of that part | 51.93 GB | 0.595 | **72.7%** |
| mixed types, larger | 58.68 GB | 0.593 | 72.5% |

- Keeping a few small, sensitive parts at higher types beat a larger stock file.
- Better rounding was worth as much as 6.75 GB of extra bits.
- A picker that simply adds up each part's error did much worse, 3.56 against 1.01 for our hand-made mix. Errors in some parts do
  not add up. This was an early warning about the failure in section 5.2.

### 8.2 Trellis rounding on Qwen3-0.6B (28 November)

Every linear layer at about 2 bits:

| File | Bits a weight | Wiki KLD | Same top word |
|---|---|---|---|
| stock IQ2_XXS, one type throughout | about 2.05 | 3.65 | |
| Q2_0, GPTQ rounding | 2.25 | 1.652 | 45.6% |
| trellis, LDLQ rounding | 2.046 | 1.021 | 52.9% |
| trellis, YAQA rounding | 2.046 | **0.812** | 58.1% |

Trellis was about 4 times closer than stock at the same size. YAQA, which adds the output side, beat LDLQ only once it had enough
text. With little text it lost, 1.44 against 1.16, while its own estimate claimed a win. No 2-bit file of this small model was usable.

### 8.3 The plan against the format: Qwen3.5 4B (1 to 4 December)

![Figure 19. Qwen3.5 4B Heretic with trellis codes, against the stock ladder. The NARIQ point uses the same trellis codes and bytes as WICK-2, with a different plan. These files run only on our engine.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/qwen35-4b-trellis.svg)

| File, at IQ2_XXS's bytes | Mean KLD | Median KLD | Same top word | Mean KLD, tool work |
|---|---|---|---|---|
| stock IQ2_XXS | 0.561 | 0.348 | 68.5% | 1.141 |
| NARIQ (same codes, our reading of its plan) | 1.044 | 0.562 | 59.5% | 1.302 |
| **WICK-2** (our plan) | 0.336 | **0.172** | 75.6% | 0.781 |
| **HEAL-WICK-2** (healed) | **0.321** | 0.178 | **76.0%** | **0.613** |

- **Our plan had 40% less mean drift than stock**, and half the median.
- **The plan made the difference.** With the same codes and bytes, the other plan drifted three times as much as ours.
- At IQ1_M's bytes the result held: 0.606 for our plan, 0.566 healed, 1.066 for stock.
- On a home RTX 5070 Ti, the trellis files wrote 279 tokens a second against stock's 258.

### 8.4 Healing

Healing tunes a squeezed file's scales toward the full model's odds and never touches the codes.

| Measure | WICK-2 | Healed | Change |
|---|---|---|---|
| Mean KLD, wikitext | 0.336 | 0.321 | 4.5% less |
| Median KLD, wikitext | 0.172 | 0.178 | 3.5% more |
| Mean KLD, tool work | 0.781 | 0.613 | 21.5% less |
| Held-out jobs passed, of 65, one round | 19 | 23 | within noise |

It helped most on the kind of text it practised on. Qwen3-4B showed the same: a heal on text cut text drift by 23% and agent drift by 8%, and a
heal on agent chats cut them by 7% and 31%. Standard types have no such side scales, so WickTrim no longer heals.

### 8.5 Choosing the format by sensitivity

We tried a simple rule on Qwen3.5 4B: sensitive parts get I-quants, less sensitive parts get the faster K-quants. At 2 bits it drifted more than
stock (0.648 against 0.559). At about 3.5 bits, K-quants wrote only 3% faster than I-quants (248 against 240 tokens a second) and drifted
more (0.124 against 0.115). A rule of thumb did not replace pricing each choice.

### 8.6 Why we left trellis

A trial on Qwen 4 35B gave trellis a tie with stock IQ3_XXS: KLD 0.316 against 0.320, and 161 against 162 tokens a second. It changed only
two layers, so it does not show whether trellis would help the whole model. We stopped the full trellis runs for a different
reason: only our engine reads the files, and plain GGUF runs everywhere.

### 8.7 The n-gram table of Qwen 4

Qwen 4 stores a large table of word patterns, 36% of its weights. WickTrim does not plan it yet, and every released file has the full table. We measured two ways to shrink it,
against the same file with its table untouched (11.52 GB).

| Table | Saved | Wiki KLD | KLD on lesson chats |
|---|---|---|---|
| Q3_0 | 2.6 GB | 0.030 | 0.036 |
| Q2_KV, a type of our engine | 5.1 GB | 0.054 | 0.064 |
| Q2_0 | 5.8 GB | 0.108 | 0.129 |
| only the rows seen in our own chats kept | up to 89% of rows | 0.553 | 0.737 |
| no table | all of it | 1.687 | 1.803 |

Dropping rarely read rows costs far too much. Fewer bits is a real trade: speed did not change, and Q2_KV saved nearly as much as Q2_0
for half the drift.

**Fewer bits only for rows that are read least (22 December).** We counted which of the 160 million rows are read in 78 million tokens of varied Latin-script text
and code, then stored the least-read ones at 2 bits, with the scale fitted to each block, and the rest at 8 bits. The rest of the file is the first version of our 3-bit file.

| Rows at 2 bits | Table size | Wiki KLD | Code KLD |
|---|---|---|---|
| none | 21.76 GB | 0.1592 ± 0.0020 | 0.1876 ± 0.0036 |
| the 34 million never read | 18.39 GB | 0.1606 ± 0.0020 | 0.1857 ± 0.0035 |
| the 86 million read least | 13.17 GB | 0.1651 ± 0.0021 | 0.1871 ± 0.0035 |
| all 160 million | 5.76 GB | 0.1773 ± 0.0023 | 0.2074 ± 0.0039 |

Squeezing the never-read rows cost nothing we could measure. But the plain 4-bit table of our own file is smaller than either mixed table, and it scores
0.1609, so the mix has no advantage yet. The sizes are worked out, not from real files: a table with two types needs support in our engine.

## 9. What did not work

1. **Trusting the estimate.** Qwen 4's finished files beat stock, but its estimate was never checked part by part. It failed on Glimmer. New prices must now pass the check.
2. **Cutting or folding half the experts** to pay for more bits.
3. **Planning with a short ladder and ordinary rounding.** On Cascade the planner had little to choose between until better rounding
   made Q2_0 usable.
4. **Judging by drift alone.** Two files drifted less than a stock file and still failed a basic question.
5. **Judging by a two-layer trial.** Glimmer tied in the trial and lost badly in full.
6. **Tuning after a good plan.** Forward tune found nothing left to fix on Qwen 4. It did help Glimmer's remade file (section 5.10).
7. **Leaving the small parts alone.** Our planner skips a few small matrices on Qwen 4. A rival file kept them at 8 bits, and that accounted
   for most of its lead over ours. Our released files now do the same.
8. **Ignoring speed in the plan.** Glimmer's first IQ4_XS file drifted 37% less than stock but wrote 11% slower. A plan that kept more tensors at the fast
   type fixed it.
9. **Rules of thumb** for formats, and simple error sums in place of a price.
10. **Stretching rounded rows back to full length** as a standard step. It helped Glimmer and made Cascade 25% to 37% worse (section 5.14).
11. **Planning Granite 1B's experts.** One type for every expert matrix beat our plan by 2.8% (section 6.4).
12. **Finer corrections.** Correcting each part's price from finished whole files, or picking the best of eight files, gained nothing on Qwen3-0.6B (section 6.4).

**Runs that ended without a result.** These support no claim in either direction.

| Run | What happened |
|---|---|
| Same-size test against a GSQ-RCO file on Qwen 4 (22 December) | reached its cost cap before any file was scored; writing each file took about 31 minutes of processor time. A later run that day scored it (section 5.6) |
| Trellis size ladder on Qwen3.5 4B (7 December) | ran out of card memory at the first size; its statistics were lost |
| Full trellis runs on Qwen 4 and Cascade (21 December) | stopped by us when we moved to plain GGUF |
| Heal and expert cut on Inkling 2 Mini (30 November) | too little practice text for the heal; the cut file was never built |

## 10. Limitations

- **Drift is not job success.** Every main result is a distance from the full model. In two small tests, closer files did not
  clearly pass more jobs. Held-out job scores for the released files are unproven in our lab, as we have yet to test.
- **No large model has had every part tested for real.** Section 6.4 did that on Qwen3-0.6B and on the experts of Granite 1B, and only the first gained from it.
- **Four large models.** Glimmer and Cascade both needed a second try with corrected prices, and Cascade's correction has been used for one released file and four mixes.
- **The GSQ-RCO comparisons are few, and only by drift.** On Qwen 4 we scored eleven GSQ-RCO files from two makers, and few pair up with ours by both kinds of size. On Glimmer only
  the 3-bit files pair up by size. ISTA DASLab have tested their files on real tasks, and we have not tested ours.
- **Speeds moved by up to about 5% between runs of the same file** on the A100, so small speed gaps in section 5.1 mean little.
- **Borrowed prices.** The plans for Qwen's own Qwen 4 use prices calculated on its Uncensored version. Prices from the model itself might
  do better.
- **Cascade's yardstick is our own.** llama.cpp has no file at 14.3 GB, so we compared with two plain mixes we made. A better plain
  mix may exist. At 16 and 17 GB we compared with public files only, and at 15.2 GB with nothing but our own.
- **Glimmer's correction and its main test share a text.** Its six layers were measured on the wikitext test it is scored
  on in section 5.2. On fresh text its first 3-bit file fell further behind Xylolabs' (section 5.8). The remade one used both first tests in its plan, so use its fresh scores (section 5.10). The same goes for the files of sections 5.13 and 5.14, whose versions were also chosen by their fresh scores. The larger files' fresh scores are in section 5.11, and the IQ4_XS size lost its Wikipedia lead there.
- **NemoChonk's plan was corrected on both of its first test texts.** Use the fresh scores in section 5.8 instead.
- **The three mixed Cascade files leaned on the wikitext test, lightly.** Their plan was scaled with our finished files' scores on it. Their code scores are independent.
- **No file with experts removed** has been measured, so the 0-bit rung is a design with estimates behind it.
- **One run each.** The ± margins cover the choice of test text, not a repeat of the whole run with new calibration text.
- **Speed is not in the price.** The plan can pick a mix that writes slower than stock. For Glimmer's IQ4_XS size we got around this by timing several plans.
- **One type per tensor.** Busy and rare experts in the same layer must share a type.
- **Home speed.** The released files were timed on data-centre cards. Speed on a 16 GB home card is unproven in our
  lab, as we have yet to test.
- **Our versions of other methods.** Our GPTQ, LDLQ, YAQA and NARIQ results come from our own code. A gap to a paper's
  numbers may be ours.

## 11. Cost of a run

Most of the cost is measuring sensitivity on a large card. These are rental prices for whole runs.

| Run | About |
|---|---|
| Types by part, Qwen3-4B | $3 |
| Keep, cut or fold, Qwen3.6 35B, three rentals | $3 |
| Glimmer second try: plan, rounding and tests | $6 |
| Glimmer, three more sizes | $17 |
| Glimmer, attention and feed-forward priced apart | $4 |
| Glimmer remade at three sizes | $11 |
| Glimmer on fresh text and 14 languages, with forward tune | $3 |
| Glimmer rounded again, stopped after a quarter | $3 |
| Glimmer, new plans and a bigger importance matrix | $5 |
| Glimmer, those two files rounded and stretched | $6 |
| Stretching the finished NemoChonk, Qwen 4 and Cascade files | $6 |
| Qwen 4 part-swap test | $2 |
| Qwen 4 joining matrices: tests of all four sizes | $4 |
| Learned rounding of the Qwen 4 file | $11 |
| Cascade 3, 14 GB file: plan, rounding and tests | $6 |
| Qwen 4 35B, Qwen's own weights: making the files, rounding, tests, four sizes | $28 |
| Cascade 3, two bigger sizes, rounding only | $5 |
| Cascade 3, full run, two sizes | $37 |
| Qwen 4 35B, full run, two sizes | $90 |

The program's first Qwen3-0.6B run took about 54 minutes on a processor. The studies of 25 December (section 5.5, fourth run, and section 6.4) used our own computers and no rental.

## 12. Next steps

1. **Held-out jobs** for the released files, at home on a 16 GB card.
2. **Cascade on a 16 GB card**: speed, room for chat and tool calls, and a plain mix with our rounding to show what the plan adds.
3. **A real expert cut.** We plan to choose experts with HOPE and REAP, keep 80% to 90% of them, and compare with an uncut file of the same
   size. Neither method has been applied to any file so far.
4. **Speed in the price**, so a 4-bit plan keeps stock speed.
5. **The parts we don't plan yet** (n-gram table, token table, output head and the joining matrices) as planned parts of a full-size file. After that, our plan with
   our rounding at the GSQ-RCO file's size.

All of these are unproven in our lab, as we have yet to test.

## 13. Check it yourself

Everything is in [MouseWurX/WickTrim](https://github.com/MouseWurX/WickTrim).

| To do this | Look here |
|---|---|
| Read the method beside the code that does it | [docs/method-to-code.md](https://github.com/MouseWurX/WickTrim/blob/main/docs/method-to-code.md) |
| Rebuild a plan, remake a file, or score one | [docs/reproduce.md](https://github.com/MouseWurX/WickTrim/blob/main/docs/reproduce.md) |
| See the run and raw scores behind each released file | [runs](https://github.com/MouseWurX/WickTrim/tree/main/runs) |
| Read the scripts themselves | [src/wicktrim/scripts](https://github.com/MouseWurX/WickTrim/tree/main/src/wicktrim/scripts) |
| Shrink your own model | the [README](https://github.com/MouseWurX/WickTrim#readme) |

- **What you can repeat exactly:** the plans of nineteen of the 21 planned files in the repository, from the prices we publish. The three mixed Cascade files also need the scores we publish for our other Cascade files. For the 14.31 GB Cascade file, 2 of its 46 planned weights come out differently, because one input was not kept. For Qwen 4's 29.40 GB file it is 1 of 340, and we have not found out why.
- **What you can score again:** every released file, against the full model, on public text.
- **What you can't repeat:** the price measurements themselves, because part of that text is private. With your own text, the same code makes your own prices.
- **One full-size file, made again.** On 23 December [one public script](https://github.com/MouseWurX/WickTrim/blob/main/docs/reproduce.md#3-make-a-published-file-again) made our 17.98 GB Cascade file and llama.cpp's file of the same types again, from public parts, on one rented A100: 65 minutes and $2.27.
  Both scored the same as the first time to every printed digit: 0.0526 on wikitext and 0.0243 on code for ours, 0.0747 and 0.0282 for llama.cpp's. The new files are 32 bytes longer, because the header holds folder names, so
  their checksums differ. We did not compare the weights one by one. This was our own repeat, and we know of none by anyone else yet. The other full-size files have not been made again.
- **Fixed inputs.** Each run pins the model revision and checks every download against its hash. Each file's page lists its size and the start of its SHA-256.

## Credits

The idea of a width per tensor under a byte budget, and the template mask, come from NariQ. The two-sided estimate comes from YAQA. The
exact-budget pick follows RCO, and the goal of the learned rounding follows GSQ. The GGUF format, the types and llama-quantize are
llama.cpp's (MIT). Expert pruning follows REAP, and HOPE is planned next. The trellis studies used ideas and code from
QTIP, QuIP, QuIP# and NariQ, under their licences. Forward tune follows FWSP. Each of these does a different job, and WickTrim brings them
together. Ours are the grammar mask and job weighting, the check and correction of the prices, and the rounding search. The shared
budget for cuts and types is our own code, but the ideas behind it were already out there. The budget follows NariQ and GSQ-RCO. Bayesian
Bits, ProQuant and DartMoQP also had cuts as 0 bits before us, and we learned of their work on 28 December 2026.

## References

- van Baalen, M., Louizos, C., Nagel, M., Amjad, R. A., Wang, Y., Blankevoort, T. and Welling, M. (2020). Bayesian Bits: Unifying Quantization and Pruning. arXiv:2005.07093.
- Chee, J., Cai, Y., Kuleshov, V. and De Sa, C. (2023). QuIP: 2-Bit Quantization of Large Language Models With Guarantees. arXiv:2307.13304.
- Chen, J., Yan, X., Bao, C., Chen, X. and Zhang, Y. (2026). ProQuant: Preserving Expert Quality over Quantity in Ultra-Low-Bit Quantization of Mixture-of-Experts Models. arXiv:2610.30779.
- Chen, Y. et al. (2025). Collaborative Compression for Large-Scale MoE Deployment on Edge. arXiv:2509.25689.
- Dadgarnia, A. et al. (2026). GSQ (ISTA DASLab). arXiv:2604.18556.
- Frantar, E., Ashkboos, S., Hoefler, T. and Alistarh, D. (2022). GPTQ. arXiv:2210.17323.
- Helcig, M. and Alistarh, D. (2026). Model Compression with Exact Budget Constraints via Riemannian Manifolds (RCO, ISTA DASLab). arXiv:2605.00649.
- Kim, D. (2026). NariQ: Sub-3-Bit Quantization for Long-Horizon Agentic Tasks. arXiv:2611.26157.
- Lasby, M. et al. (2025). REAP: router-weighted expert activation pruning for mixture-of-experts compression (Cerebras).
- Tseng, A., Chee, J., Sun, Q., Kuleshov, V. and De Sa, C. (2024). QuIP#. arXiv:2402.04396.
- Tseng, A., Sun, Q., Hou, D. and De Sa, C. (2024). QTIP. arXiv:2406.11235.
- Tseng, A. et al. (2025). Model-Preserving Adaptive Rounding (YAQA). arXiv:2505.22988.
- Tseng, A. M., Kaul, P., Zancato, L., Xia, W. and Soatto, S. (2026). Higher-order pruning of experts in mixture-of-experts language models (HOPE). arXiv:2609.18916.
- Yao, L. (2026). FWSP. arXiv:2611.34612.
- Zhang, Z., Wang, J., Li, Z., Qiao, P. and Zhang, L. (2026). DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models. arXiv:2612.18252.
- llama.cpp (ggml-org). https://github.com/ggml-org/llama.cpp

## Appendix A. The stock ladder of Qwen3.5 4B Heretic

The stock files behind Figure 19, on wikitext-2, one L40S, 3 to 4 December. All use an importance matrix.

| Type | Mean KLD | Same top word |
|---|---|---|
| IQ1_S | 1.485 | 51.0% |
| IQ1_M | 1.066 | 57.8% |
| IQ2_XXS | 0.563 | 68.6% |
| IQ2_XS | 0.408 | 72.3% |
| IQ2_S | 0.367 | 73.5% |
| Q2_K_S | 0.307 | 76.5% |
| IQ2_M | 0.265 | 77.6% |
| Q2_K | 0.251 | 78.3% |
| IQ3_XXS | 0.152 | 82.8% |
| Q3_K_S | 0.144 | 83.5% |
| IQ3_XS | 0.113 | 85.8% |
| IQ3_S | 0.103 | 85.8% |
| IQ3_M | 0.102 | 86.0% |
| Q3_K_M | 0.089 | 87.1% |
| Q3_K_L | 0.088 | 86.6% |
| Q4_0 | 0.057 | 90.5% |
| IQ4_XS | 0.042 | 90.5% |
| IQ4_NL | 0.037 | 91.9% |
| Q4_K_M | 0.034 | 91.5% |
| Q4_K_S | 0.033 | 92.6% |
| Q5_K_S | 0.019 | 93.6% |
| Q5_K_M | 0.018 | 93.8% |
| Q6_K | 0.006 | 97.2% |
| Q8_0 | 0.003 | 98.4% |

## Appendix B. Where each number comes from

| Studies | Source |
|---|---|
| 1, 2 | full runs of 21 December, speed runs of 21 and 22 December |
| 3 | `q4round3-summary.txt`, `q4round3-kld-wiki.tsv`, `q4round3-kld-code.tsv` |
| 4 | full run of 21 December |
| 5, 6 | `glimround-summary.txt`, `glimround-kld-wiki.tsv`, `glimround-kld-code.tsv` |
| 7, 8 | full run of 21 December, as on the model page |
| 9, 10, 20, 21, 22 | Bob's dissertation, chapter 6 (`bits-jobs__results.tgz`, `trellis-pilot__*.tsv`) |
| 64 | the program's own report, plan and checks: [qwen06-program](https://github.com/MouseWurX/WickTrim/tree/main/runs/qwen06-program) |
| 65, 66, 67 | scores, plans and the scripts that compare them: [plan-method](https://github.com/MouseWurX/WickTrim/tree/main/runs/plan-method) |
| 11, 41, 51 | the program's own reports; WickTrim's `docs/studies.md` |
| 12 | `glimprobe-probe.txt`; prediction check in `plain_correct.py` |
| 13, 14 | notes in `iq_round.py` and pull request 512 |
| 15 | Bob, `app/model-lab/specs/fwtune/` (pull request 482) |
| 16 | `q4ftune-summary.txt` |
| 17, 26 | trial logs of 21 December |
| 18 | Bob, `app/model-lab/specs/merge-bits/` (pull request 481) |
| 19, 25 | Bob's dissertation, chapter 6 |
| 23, 24 | `4b-wicktrim-kld.tsv`, `4b-wicktrim-jobs-vs-frame.md` |
| 27, 28 | `word-table__results.tgz`, `table-bits__results.tgz` |
| 29 | `casround-summary.txt`, `casround-kld-wiki.tsv`, `casround-kld-code.tsv`, `casround-probe-kld.tsv` |
| 30, 31, 32 | `q4reground-summary.txt`, `q4reground-kld-wiki.tsv`, `q4reground-kld-code.tsv`; sizes and speeds as on the model page |
| 33, 34 | `glimlad-summary.txt`, `glimlad-kld-wiki.tsv`, `glimlad-kld-code.tsv` |
| 35, 36 | `q4parts-summary.txt`, `q4parts-kld.tsv`, `q4parts-kld-code.tsv` |
| 37, 38 | `q4join-summary.txt`, `q4join-kld.tsv`, `q4join-kld-code.tsv`, `q4join-result.json` |
| 39, 40 | `cassize-summary.txt`, `cassize-kld-wiki.tsv`, `cassize-kld-code.tsv` |
| 43 | `casnl-summary.txt`, `casnl-kld-wiki.tsv`, `casnl-kld-code.tsv`, `cascask-summary.txt` |
| 46, 47 | `casmix-summary.txt`, `casmix-result.json` |
| 48 | `nemotrim-summary.txt`, `nemotrim-result.json`, `nemotrim-kld.tsv`, `nemotrim-kld-code.tsv`, `nanoriv-summary.txt` |
| 50 | `q4mid-summary.txt`, `q4mid-result.json`, `q4mid-kld.tsv`, `q4mid-kld-code.tsv` |
| 54 | `glimsplit-summary.txt`, `glimsplit-kld-wiki.tsv`, `glimsplit-kld-code.tsv` |
| 55 | `glimre-summary.txt`, `glimre-result.json`, `glimcode-summary.txt` |
| 57 | `charts-glimmer-out.tgz`, `charts-nemochonk-out.tgz`; [every-maker](https://github.com/MouseWurX/WickTrim/tree/main/runs/every-maker) |
| 58 | `glimwhy-report.txt`; [glimmer-why](https://github.com/MouseWurX/WickTrim/tree/main/runs/glimmer-why) |
| 60 | `charts-qwen4-out.tgz`; [every-maker](https://github.com/MouseWurX/WickTrim/tree/main/runs/every-maker) |
| 63 | `glimtwo-out.tgz`; [glimmer-two](https://github.com/MouseWurX/WickTrim/tree/main/runs/glimmer-two) |
| 62 | `glimlen-out.tgz`, `stretch-summaries.tgz`, `stretch-cascade-out.tgz`; [stretch](https://github.com/MouseWurX/WickTrim/tree/main/runs/stretch) |
| 61 | `glimplan-out.tgz`, `glimmat-out.tgz`, `glimcode-summary.txt`; [glimmer-new-plans](https://github.com/MouseWurX/WickTrim/tree/main/runs/glimmer-new-plans) |
| 59 | `glimagain-out.tgz` |
| 56 | `glimcode-summary.txt`, `glimcode-result.json`, `glimcode-langs.tgz` |
| 52, 53 | `nemosmall-summary.txt`, `nemosmall-result.json`, `nemosmall-speed.tsv`, `nemoladder-summary.txt` |
| 49 | `fresh-glimmer-summary.txt`, `fresh-glimmer-result.json`, `fresh-nemochonk-summary.txt`, `fresh-nemochonk-result.json` |
| 44 | `glimgsq-summary.txt`, `glimgsq-kld-wiki.tsv`, `glimgsq-kld-code.tsv`, `glimgsq-sizes.tsv` |
| 45 | `q4gsq-summary.txt`, `q4gsq-kld-wiki.tsv`, `q4gsq-kld-code.tsv` |
| 42 | `glimfast-summary.txt`, `glimfast-kld-wiki.tsv`, `glimfast-kld-code.tsv` |
| Text length check | Bob, `app/model-lab/specs/quick-check/` (pull request 472) |
| Appendix A | `wick-tree-stock__results.tgz` |
