<div align="center">

<img src="docs/logo/wicktrim-icon.svg" width="72" alt="">

# WickTrim

**Squeeze a language model to an exact file size, and spend the bytes where they matter most.**

[![Paper](https://img.shields.io/badge/Paper-technical_report-c2700c)](https://huggingface.co/spaces/MouseWurX/WickTrim-paper)
[![Models](https://img.shields.io/badge/Models-Hugging_Face-c2700c?logo=huggingface&logoColor=white)](#models)
[![Video](https://img.shields.io/badge/Video-explained-c2700c?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=_x4YjVZVz5Q)
[![Tests](https://github.com/MouseWurX/WickTrim/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MouseWurX/WickTrim/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/License-GPL--3.0-666666)](LICENSE)

[Paper](https://huggingface.co/spaces/MouseWurX/WickTrim-paper) ·
[Results](#results) ·
[Quick start](#quick-start) ·
[Method](#method) ·
[Check it yourself](docs/reproduce.md) ·
[All studies](docs/studies.md) ·
[Limits](#limits) ·
[Cite](#citation)

</div>

WickTrim takes a model from Hugging Face and a size, and gives you a plain GGUF of that size. Instead of one recipe for the
whole model, it measures how much each weight matrix matters to the model's next words, then picks a standard llama.cpp type for
each one so that the total damage is as small as those bytes allow. The file uses only standard llama.cpp types, so it needs no
new engine and no patches.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img src="docs/results-light.svg" width="860" alt="Mean KL divergence from the full model on wikitext-2 at about the same file size, lower is closer. Qwen 4 35B-A3B at IQ3_XXS size: WickTrim 0.110, llama.cpp 0.266. At IQ4_XS size: 0.048 and 0.098. At Q4_K_M size: 0.036 and 0.082. At Q5_K_M size: 0.031 and 0.044. Muse Glimmer 1.5 30B at IQ3_XXS size: 0.068 and 0.105. At IQ4_XS size: 0.015 and 0.022. At Q4_K_M size: 0.008 and 0.017. At Q5_K_M size: 0.003 and 0.005. Nemotron-Labs Cascade 3 30B with 4-bit experts: 0.053 and 0.075. At 18.90 GB: 0.037 and 0.040. At 22.57 GB: 0.032 for both.">
</picture>

<sub>Both bars of a pair are files with the same number of bytes, except on Qwen 4, where ours are 0.4% to 1.4% bigger. These are our best files; the ones that
lost or broke, and a rival's file, are in [Results](#results). The 14 GB Cascade file is not drawn, because llama.cpp has no file of that size to set beside it. Closeness is not the same as doing more jobs right, and we have not shown that it is.</sub>

## Check it yourself

Everything our published files were made with is in this repository. The code of our closest rivals, ISTA DASLab's [GSQ](https://github.com/IST-DASLab/GSQ) and [RCO](https://github.com/IST-DASLab/RCO), is public too, so you can compare them.

| | |
|---|---|
| **[Repeat it](docs/reproduce.md)** | rebuild nine of our plans from the published prices in seconds, run the whole method on a small model, or make a published file again on one 80 GB card, with the scores to expect |
| **[Read it](docs/method-to-code.md)** | each step of the method, and the function that does it |
| **[See the runs](runs/README.md)** | the script, versions and raw scores behind every published file |

Not everything can be repeated: the prices of the large models were measured on text that is partly private. [Here is what that means](docs/reproduce.md#what-you-cant-repeat-and-why).

## Highlights

- **Closer at four sizes of Qwen 4 35B-A3B.** KL divergence from the full model is 59%, 51%, 56% and 29% lower than llama.cpp's files,
  from 3 to 5 bits. Our files are 0.4% to 1.4% bigger. Three write at 98% of llama.cpp's speed or more, the 5-bit one at 96%.
- **And at four sizes of Glimmer 1.5 30B**, a dense model: 35%, 31%, 52% and 37% lower, at 99% of llama.cpp's speed or more.
- **Rounding alone can be enough.** On Cascade 3 at 18 GB, our rounding on llama.cpp's own types is 30% closer, at the same bytes and speed.
- **Exact size.** The program's file spends the bytes of the llama.cpp file it is compared with. Our Qwen 4 files are the exception: some small
  matrices were added at more bits after the plan.
- **Prices checked against reality.** The estimates can be wrong, so each run squeezes a few layers for real before it plans.
- **Rounding that looks at the whole layer.** The codes inside the file are searched again for the least change in each layer's
  output, with the same types and bytes.
- **Tested against its rivals every time.** Each run also builds llama.cpp's own file, and its planner's file when your
  llama.cpp has one, and tells you when one of them is better.
- **A command and a desktop app.** Both run the same steps, and a stopped run carries on where it was.

> [!NOTE]
> This is an early release. The 30B-class results below were made with the scripts in this repository, driven by our own
> [run scripts](runs/README.md). The packaged program itself has so far run from start to finish on small models only, on a processor. Read [Limits](#limits) before you
> rely on it.

## News

- **23 December 2026.** Our files beside 15 public GSQ-RCO files by two makers, ISTA DASLab and Xylolabs, on Qwen 4 and Glimmer. At 3 bits we are ahead of some and behind
  others ([the numbers](#against-gsq-rco)).
- **23 December 2026.** [Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF) at 17.98 GB: 30% closer than llama.cpp's file of the same types, bytes and speed, from
  our rounding alone. At 18.90 GB, with IQ4_NL experts, ours is 9% closer than llama.cpp's on wikitext and 10% on code. At 22.57 GB it is level on wikitext and 9% closer on code.
- **23 December 2026.** [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF) at IQ4_XS size, 31% closer than llama.cpp's and 99% as fast. It replaces a plan that was too slow to publish.
- **23 December 2026.** The program now plans the output head and the word embeddings too. On Qwen3 0.6B that made its file 39% closer at the same size
  ([study 25](docs/studies.md#25-the-program-with-the-head-and-embeddings-planned)). At full size it is unproven in our lab, as we have yet to test.
- **23 December 2026.** New [Qwen 4 35B-A3B](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF) files at all four sizes, with the small joining
  matrices at 8 bits or more: 29% to 59% closer than llama.cpp's files. The idea came from ISTA DASLab's file, and ours is now about level with it at 3 bits
  ([the numbers](#against-gsq-rco)).
- **22 December 2026.** [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF) at two more sizes: 52% closer than
  llama.cpp's Q4_K_M and 37% closer than its Q5_K_M. A third, at IQ4_XS size, was closer but too slow, so we did not publish it.
- **22 December 2026.** [Qwen 4 35B-A3B](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF), Qwen's own weights, at four sizes: 22% to 41% closer than llama.cpp's
  files. In the same test, [ISTA DASLab's GSQ-RCO file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) came out ahead of ours.
- **22 December 2026.** [Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF) at
  14.31 GB, meant for 16 GB cards: 78% closer than our own plain mix of the same size. Not yet tried on a real 16 GB card.
- **22 December 2026.** WickTrim is out as a program and a desktop app.
- **22 December 2026.** [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF) at 3 bits, 35% closer
  than stock. Our first try had lost to stock; checking the prices on real layers fixed it.
- **22 December 2026.** Learned rounding for [Qwen 4 35B-A3B Uncensored](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF):
  the 3-bit file goes from 33% to 39% closer than stock.
- **21 December 2026.** The first plain-GGUF files, for Qwen 4 35B-A3B Uncensored at 3 and 4 bits.

## Results

Mean KL divergence (KLD) from the full BF16 model on wikitext-2's test part. Lower is closer. Every llama.cpp file was made from the
same weights with an importance matrix.

| Model | Size | WickTrim | llama.cpp | Outcome |
|---|---|---|---|---|
| Qwen 4 35B-A3B | 26.09 GB (IQ3_XXS) | **0.110** | 0.266 at 25.82 GB | better, no slower |
| Qwen 4 35B-A3B | 31.07 GB (IQ4_XS) | **0.048** | 0.098 at 30.85 GB | better, 98% of the speed |
| Qwen 4 35B-A3B | 33.74 GB (Q4_K_M) | **0.036** | 0.082 at 33.29 GB | better, no slower |
| Qwen 4 35B-A3B | 36.97 GB (Q5_K_M) | **0.031** | 0.044 at 36.81 GB | better, but slower: 96% |
| Qwen 4 35B-A3B Uncensored | 25.82 GB (IQ3_XXS) | **0.162** | 0.268 | better, same speed |
| Qwen 4 35B-A3B Uncensored | 30.85 GB (IQ4_XS) | **0.066** | 0.096 | better, but writes at 92% to 99% of the speed, by card |
| Muse Glimmer 1.5 30B | 11.50 GB (IQ3_XXS) | **0.068** | 0.105 | better, on the second try (the first: 0.345) |
| Muse Glimmer 1.5 30B | 16.94 GB (Q4_K_M) | **0.008** | 0.017 | better, 54 against 52 tokens a second |
| Muse Glimmer 1.5 30B | 19.81 GB (Q5_K_M) | **0.003** | 0.005 | better, 48 against 46 tokens a second |
| Muse Glimmer 1.5 30B | 15.26 GB (IQ4_XS) | **0.015** | 0.022 | better, 99% of the speed |
| Muse Glimmer 1.5 30B, slower plan | 15.26 GB (IQ4_XS) | **0.014** | 0.022 | **failed on speed**: closer, but 89% of the speed; not published |
| Muse Glimmer 1.5 30B, first try | 15.26 GB (IQ4_XS) | 0.125 | **0.022** | **worse**, made before we checked prices on real layers |
| Nemotron-Labs Cascade 3 30B-A3B | 17.98 GB (MXFP4 experts) | **0.053** | 0.075 | better, same speed; rounding only |
| Nemotron-Labs Cascade 3 30B-A3B | 18.90 GB (IQ4_NL experts) | **0.037** | 0.040 | better; rounding only |
| Nemotron-Labs Cascade 3 30B-A3B | 22.57 GB (Q5_0 experts) | 0.032 | 0.032 | level here, 9% closer on code (0.0121 against 0.0133), same speed |
| Nemotron-Labs Cascade 3 30B-A3B, plan only | 17.98 GB (MXFP4 experts) | 0.074 | 0.074 | tie |
| Nemotron-Labs Cascade 3 30B-A3B | 14.31 GB | **0.125** | none of this size; 0.572 for our own plain mix | better than the mix, same speed |
| Nemotron-Labs Cascade 3 30B-A3B | 11.97 GB | 1.071 | 1.565 at 10.64 GB | **broken**, fails a simple question; removed |
| Qwen3 0.6B, first quick run of this program | 0.35 GB (IQ3_XXS) | **0.357** | 0.770 | **broken**, fails a simple question |
| Qwen3 0.6B, with the output head and embeddings planned | 0.35 GB (IQ3_XXS) | **0.218** | 0.770 | better, no slower |

llama.cpp's Qwen 4 files gain from the same small matrices too. With them, and at our files' bytes, they score 0.235, 0.087 and 0.041 at IQ3_XXS, IQ4_XS and
Q5_K_M, so ours are still 53%, 45% and 23% closer. At Q4_K_M theirs scores 0.075, in a file 0.25 GB smaller than ours. Those files also
wrote 3% to 11% faster than ours
([study 24](docs/studies.md#24-qwen-4-with-better-joining-matrices)).

The 14.31 GB Cascade file is measured against the better of two plain mixes we made from standard types. The larger 17.98 GB llama.cpp
file is still closer to the full model than it is. The rounding did the work there, and what the plan adds is unknown
([study 17](docs/studies.md#17-cascade-3-at-14-gb)). And our 17.98 GB file is beaten by a stock choice 0.9 GB larger: with experts
at IQ4_NL, llama.cpp's file scores 0.040 and ours 0.037 ([study 28](docs/studies.md#28-cascade-3-with-iq4_nl-experts)).

In the last two rows, llama.cpp's own planner reached 0.463 at the same size, and its file answered the question.

### Against GSQ-RCO

GSQ rounding with RCO's choice of types is the strongest rival we know of, and two groups publish files made with it: ISTA DASLab, who made both methods, and Xylolabs. At 3 bits:

| Model | WickTrim against | KLD, wikitext-2 | KLD, source code | |
|---|---|---|---|---|
| Qwen 4 35B-A3B | ISTA DASLab, the same room on the card | **0.107** against 0.117 | 0.131 against 0.128 | about level |
| Qwen 4 35B-A3B | Xylolabs, the same size of model part | **0.107** against 0.140 | **0.131** against 0.147 | better, but ours takes 0.4 GB more on the card |
| Qwen 4 35B-A3B | Xylolabs, their next size, 0.7 GB more on the card | 0.107 against 0.105 | 0.131 against **0.117** | level on wikitext, worse on code |
| Muse Glimmer 1.5 30B | ISTA DASLab, the same room on the card | **0.068** against 0.074 | **0.057** against 0.060 | better |
| Muse Glimmer 1.5 30B | Xylolabs, the same file size | 0.068 against **0.064** | 0.057 against **0.050** | worse |

So we are comparable to the best public files: ahead of some and behind others. All the files we scored are in studies
[29](docs/studies.md#29-glimmer-beside-public-gsq-rco-files) and [30](docs/studies.md#30-qwen-4-beside-public-gsq-rco-files). The Qwen 4 rows gave every file the same 8-bit word table, so ours
scores a little lower here than elsewhere on this page. ISTA DASLab also report how their files do on job benchmarks, which we have not run.

**Qwen 4, in detail.** [ISTA DASLab's 3-bit file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) of Qwen 4 35B-A3B, made with GSQ rounding and RCO's choice of types,
**was closer to the full model than our first files**, and our new 3-bit file is about level with it. Every file has its full word table (the n-gram table), which can stay in main
memory, so the table shows the model part and the word table side by side.

| File | Full download | Model part + word table | KLD, wikitext-2 | KLD, source code |
|---|---|---|---|---|
| **ISTA DASLab, GSQ-RCO** | 37.3 GB, two files | 15.5 + 21.8 GB (8 bits) | **0.116** | **0.128** |
| Our plan at their size, without our learned rounding | 37.3 GB | 15.5 + 21.8 GB (8 bits) | 0.138 | 0.158 |
| Their planned layers, with everything else from our file | 25.9 GB | 14.4 + 11.5 GB (4 bits) | 0.165 | 0.185 |
| Our first 3-bit file | 25.8 GB, one file | 14.3 + 11.5 GB (4 bits) | 0.160 | 0.189 |
| **Our 3-bit file now** | 26.1 GB, one file | 14.6 + 11.5 GB (4 bits) | **0.110** | **0.134** |

Ours is now slightly closer on wikitext and theirs slightly closer on code. The last row is from a later run on another type of card, where their file scored 0.117 and
0.128, so we call it level. Their file has learned rounding and our plan in the second row does not, so this doesn't compare the two plans alone. The rows
are in studies [19](docs/studies.md#19-against-ista-daslabs-gsq-rco-file) and [24](docs/studies.md#24-qwen-4-with-better-joining-matrices).

**Most of their lead came from one small group of tensors that WickTrim didn't plan**, the joining matrices (`hc_*`). Our first file kept them at
IQ3_XXS in 0.13 GB, as llama.cpp's recipe does, and theirs at Q8_0 in 0.36 GB. With their joining matrices put into our file, its KLD fell from 0.161 to
0.109 on wikitext, and from 0.189 to 0.133 on code. That was a mixed test file ([study 22](docs/studies.md#22-which-part-makes-the-difference)). Our new files do the
same with matrices made from Qwen's own weights. Seeing it in their file is how we found it.

### All our studies

| Study | What we asked | Outcome | What we found |
|---|---|---|---|
| [Rounding on trellis codes](docs/studies.md#1-better-rounding-on-trellis-codes) | Does it help to weigh a weight's error from its output side too? | **better** | 10 to 21% closer, given enough text |
| [A type for each part](docs/studies.md#2-a-type-for-each-part) | Does a planned mix beat a fixed recipe? | **better** | 38% and 47% closer, but no more jobs passed |
| [Cuts and bits on one budget](docs/studies.md#3-cuts-and-bits-on-one-budget) | Is it worth dropping experts to pay for bits? | **estimate only** | nothing was built |
| [Same format, different planner](docs/studies.md#4-same-format-different-planner) | Is it the format or the plan? | **better** | the plan: a third of the drift with the same codes and bytes |
| [Healing](docs/studies.md#5-healing-the-squeezed-file) | Can a squeezed file be tuned back? | **better** | a little, mostly on the text it practised on. Dropped with the format |
| [Keep, cut or fold experts](docs/studies.md#6-keep-cut-or-fold-experts) | Fewer experts with more bits each? | **worse** | keeping all 256 at 2 bits won by almost 3 times |
| [Trellis codes on a large model](docs/studies.md#7-trellis-codes-on-a-large-model) | Does a special format pay off at 35B? | **tie** | only two layers were changed. We left it because only our engine reads it |
| [Qwen 4 35B-A3B Uncensored](docs/studies.md#8-plain-gguf-mixture-of-experts) | Does the plan work in plain GGUF? | **better** | about a third closer at 3 and 4 bits. The 4-bit file writes slower |
| [Glimmer 1.5, first try](docs/studies.md#9-plain-gguf-dense-first-try) | And on a dense model? | **worse** | 3 to 6 times further than stock. The prices were wrong |
| [Glimmer 1.5, corrected](docs/studies.md#13-plain-gguf-dense-corrected-prices) | Do prices checked on real layers fix it? | **better** | 35% closer at 3 bits |
| [Cascade 3](docs/studies.md#10-plain-gguf-awkward-shapes) | And where few types fit? | **tie, broken** | one file of each |
| [Cascade 3 at 14 GB](docs/studies.md#17-cascade-3-at-14-gb) | Do real prices and rounding fix it? | **better** | 78% closer than our own plain mix of that size. The rounding did it |
| [Qwen 4 35B-A3B, four sizes](docs/studies.md#18-qwen-4-at-four-sizes) | Does it hold from 3 to 5 bits? | **better** | 40%, 36%, 41% and 22% closer. The last three write 3% to 6% slower |
| [Against ISTA DASLab's GSQ-RCO file](docs/studies.md#19-against-ista-daslabs-gsq-rco-file) | Are we ahead of the best rival? | **worse** | our plan, without rounding, drifts 19% more at the same size |
| [Their file, our tables](docs/studies.md#20-their-file-with-our-tables) | Where does their lead come from? | **outside the plan** | with the unplanned parts of our file it is about level with ours |
| [Glimmer 1.5, three more sizes](docs/studies.md#21-glimmer-at-three-more-sizes) | Does the fix hold at 4 and 5 bits? | **better, failed on speed** | 52% and 37% closer at Q4_K_M and Q5_K_M sizes. The IQ4_XS size writes 11% slower |
| [Which part makes the difference](docs/studies.md#22-which-part-makes-the-difference) | Which unplanned part gives them the lead? | **the joining matrices** | they take our file from 0.161 to 0.109. The word tables hardly matter |
| [Qwen 4 with better joining matrices](docs/studies.md#24-qwen-4-with-better-joining-matrices) | Does that fix hold at every size? | **better** | 59%, 51%, 56% and 29% closer than llama.cpp. Its files gain from the fix too, but less |
| [Fewer bits for rows read least](docs/studies.md#23-fewer-bits-for-rows-read-least) | Can the word table mix 8 and 2 bits? | **no gain** yet | a small cost in drift, but the plain 4-bit table is smaller and as good |
| [Learned rounding](docs/studies.md#11-learned-rounding) | Better codes at the same types and bytes? | **better** | another 10% on wikitext. On code, about the size of the error |
| [Tuning with forward passes](docs/studies.md#12-tuning-with-forward-passes) | Can the finished file be tuned cheaply? | **no gain** | 4% closer on a small model, nothing on Qwen 4 |
| [This program](docs/studies.md#14-the-program-start-to-finish) | Does it all run as one program? | **broken** | the closest of three files, and the program caught its fault |
| [Cascade 3, rounding only](docs/studies.md#26-cascade-3-with-rounding-only) | Does our rounding help llama.cpp's own types? | **better, tie** | 30% closer with 4-bit experts. With 5-bit ones, level on wikitext and 9% closer on code |
| [Glimmer 1.5, a faster plan](docs/studies.md#27-glimmer-at-iq4_xs-size-with-a-faster-plan) | Can the slow size be made fast? | **better** | 31% closer at 99% of the speed |
| [Cascade 3 with IQ4_NL experts](docs/studies.md#28-cascade-3-with-iq4_nl-experts) | Is our 18 GB file the best near its size? | **better**, but | our rounding helps there too, but a stock file 0.9 GB larger beats our 18 GB one |
| [Glimmer beside public GSQ-RCO files](docs/studies.md#29-glimmer-beside-public-gsq-rco-files) | Are we ahead on a second model? | **better** and **worse** | 8% closer than ISTA DASLab's, 6% further than Xylolabs' |
| [Qwen 4 beside public GSQ-RCO files](docs/studies.md#30-qwen-4-beside-public-gsq-rco-files) | And with two makers on Qwen 4? | **better**, **level** and **worse** | closer at the same size, level with ISTA DASLab's at the same room on the card, behind Xylolabs' next size on code |
| [This program, head and embeddings planned](docs/studies.md#25-the-program-with-the-head-and-embeddings-planned) | Do the parts outside the layers belong in the plan? | **better** | 39% closer than the first run, on a 0.6B model where they are half the file |
| [Mixed types on a cut model](docs/studies.md#15-mixed-types-on-a-cut-model) | Can a few sensitive parts carry a 2-bit file? | **better** | with a mix chosen by hand. A simple picker was **worse** |
| [The n-gram table](docs/studies.md#16-the-n-gram-table) | Can Qwen 4's word table shrink? | **worse** | when rows are dropped. Fewer bits is a trade: 5.1 GB for 0.054 KLD |

[docs/studies.md](docs/studies.md) has the tables. The [paper](https://huggingface.co/spaces/MouseWurX/WickTrim-paper) has the setup of each.

## Models

| Model | Files | Size |
|---|---|---|
| [Qwen 4 35B-A3B](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF) | four sizes with learned rounding; the Uncensored files are on the same page | 26.09, 31.07, 33.74 and 36.97 GB, with the word table, which can stay in main memory |
| [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF) | four sizes with learned rounding | 11.50, 15.26, 16.94 and 19.81 GB |
| [Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF) | four sizes with learned rounding; the earlier 17.98 GB file that tied is on the same page | 14.31, 17.98, 18.90 and 22.57 GB |

## Quick start

You need Python 3.10 or newer, a C++ compiler with CMake, and for anything but small models an NVIDIA card.

```bash
# 1. WickTrim
git clone https://github.com/MouseWurX/WickTrim
pip install ./WickTrim

# 2. llama.cpp (leave out -DGGML_CUDA=ON without an NVIDIA card)
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build llama.cpp/build -j --config Release
pip install ./llama.cpp/gguf-py

# 3. See whether anything is missing
wicktrim check --llama llama.cpp

# 4. Try it: a small model, little text, no card needed (about an hour on a 4-core computer)
wicktrim make Qwen/Qwen3-0.6B --size 3 --out my-model --quick --llama llama.cpp
```

`my-model` then holds the WickTrim file, llama.cpp's file of the same size, and a report that says which one is closer. Leave out
`--quick` for a file you want to keep.

### Fit it to your own work

```bash
wicktrim make Qwen/Qwen3-0.6B --size 3 --out my-model --prompts my-prompts.txt --llama llama.cpp
```

`my-prompts.txt` holds one prompt a line (or `.jsonl` with `prompt` or `messages`). The model answers them on your computer, and the
bytes go where those answers need them. One prompt in ten is held back as a test. A few hundred is a good number;
[examples/prompts.txt](examples/prompts.txt) shows the form.

### The desktop app

![The app while it makes a file](docs/window.png)

The same steps in a window, written in Rust. It runs the `wicktrim` command, so do steps 1 and 2 first. You need
[Rust](https://rustup.rs).

```bash
cargo run --release --manifest-path WickTrim/gui/Cargo.toml --bin wicktrim-app
```

If it can't find `wicktrim`, set the `WICKTRIM` variable to the command's full path.

### Commands

| Command | What it does |
|---|---|
| `wicktrim check` | says what this computer is missing, and how big a model fits |
| `wicktrim make MODEL --size SIZE --out FOLDER` | makes the file and its report. `MODEL` is a Hugging Face name or a folder with the original weights |
| `wicktrim compare FULL.gguf A.gguf B.gguf` | measures how close any GGUF files are to the full model |

`--size` takes bits (`2`, `3`, `4`, `5`, `6`), a file size (`14GB`) or a llama.cpp type (`IQ3_XXS`). With a file size, WickTrim matches the
biggest llama.cpp recipe that stays under it. Give the same command again to carry on a stopped run.

### What a run needs

| | |
|---|---|
| Memory | graphics memory of about 1.25 times the model's size on disk, over all cards together. Without a card: main memory of 2.5 times, and patience |
| Disk | about 5 times the model's size, and up to 20 GB for the tests |
| Model | the original weights, not a GGUF. Both llama.cpp and `transformers` have to support the model |
| System | full runs on Linux only so far. The tests also pass on Windows |

## Method

This is the short version of the [technical report](https://huggingface.co/spaces/MouseWurX/WickTrim-paper). [From the method to the code](docs/method-to-code.md)
names the function behind each step.

```mermaid
flowchart LR
    A[Read<br/>what each weight sees<br/>and what it affects] --> B[Price<br/>every weight at<br/>every type]
    B --> C[Check<br/>six layers<br/>for real]
    C --> D[Plan<br/>least drift for<br/>the exact bytes]
    D --> E[Round<br/>better codes,<br/>same bytes]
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

**Plan.** Each matrix has a ladder of types, each with its bytes and its drift. The planner starts everyone at the bottom, buys the upgrade that saves the most
drift per byte until the budget is spent, and then tries swaps. The budget is the bytes llama.cpp's own recipe spends on the same matrices.

**Round.** llama.cpp rounds each column of a weight on its own. We search the codes, signs and scales again by coordinate descent, looking at how the columns
act together, and minimise $`\mathrm{tr}(\Delta W\,H_{in}\,\Delta W^\top)`$. The result is used only if it measures closer than the file before it.

**Test.** The finished file meets llama.cpp's files of the same size, on text no earlier step has read.

| The report says | When |
|---|---|
| better | closer than every other file of its size, by more than the error of the test |
| slower | the same, but it writes more than 3% slower than another file |
| tie | no clear difference: use the llama.cpp file |
| worse | another file of that size is closer: use that one |
| broken | it fails a simple question the full model answers |

### How it relates to other work

| | Chooses types | Scores a choice by | Rounding | Runs in stock llama.cpp |
|---|---|---|---|---|
| llama.cpp recipes | by a fixed recipe | nothing | importance matrix | yes |
| **WickTrim** | per tensor, exact bytes | two-sided drift, checked on real layers | importance matrix, then our learned rounding | yes |
| [NariQ](https://arxiv.org/abs/2611.26157) | per tensor, exact bytes | masked loss | YAQA on trellis codes | no |
| [RCO](https://arxiv.org/abs/2605.00649) with [GSQ](https://arxiv.org/abs/2604.18556) | by its planner, for a target of bits | its own score | learned, by gradient | yes |

At 3 bits our files are [comparable to the public GSQ-RCO files: ahead of some and behind others](#against-gsq-rco). We have not measured WickTrim against files published by the
NariQ authors.

## Limits

- **We are not ahead of every rival.** On Glimmer, Xylolabs' GSQ-RCO file of our 3-bit size is 6% closer on wikitext and 11% on code. On Qwen 4, ISTA DASLab's file is about level with ours, and Xylolabs' next size up is closer on code. Our plan with our learned rounding at
  their size is unproven in our lab, as we have yet to test.
- **Nobody outside has repeated a result yet**, as far as we know. [docs/reproduce.md](docs/reproduce.md) has what you need to be the first.
- **Part of the text behind the prices is private**, so our prices can't be measured again by others, only used. The jobs in it are not the ones we judge
  models on, but some are of the same kind. The Qwen 4 prices were measured on the Uncensored version of the model.
- **The rounding text is half code**, our own public source. A model that sees other text may gain less.
- **The newest part of the plan is hardly tested.** The program now also plans the output head and the word embeddings, and keeps small matrices between layers
  (`hc_*` on Qwen 4) at 8 bits where there is room, all inside the same file size. It has done so on small models only, and is unproven in our lab, as we have
  yet to test, at full size. None of our published files were made this way. Our Qwen 4 files show that
  keeping these matrices helps, but they were made with our own run scripts, which added the bytes on top and kept some of the matrices at 16 bits. A separate word
  table, like Qwen 4's, is still copied from the llama.cpp file, and the report names every weight that is squeezed without a plan.
- **Closer is not the same as more capable.** We have measured closeness, not jobs. In the one early test of both, a file 38% closer passed 8 of 65 jobs and stock passed 10.
- **The packaged program has run on small models only**, on a processor: a 0.6B model twice, and a made-up test model. It is unproven in our lab, as we have yet to test, on a graphics card or a full-size model.
- **All three full-size models have files that came out ahead**, but each needed changes to the method first, and some of their files tied, lost or broke. Expect the same on yours. The report tells you.
- **Your own prompts** have been tested up to the measuring step, not through a finished file.
- **llama.cpp's own planner** has been compared on the 0.6B model only.
- **No experts are cut.** The paper describes cuts as the 0-bit step of the same plan. No cut it chose has been measured, and this program makes none.
- **Speed on home cards** is unproven in our lab, as we have yet to test. The planner does not price speed yet. Our
  Qwen 4 files write at 96% to 106% of the speed of llama.cpp's on a rented A100, in single runs that can be 5% off, and our first plan for a 4-bit Glimmer file was 11% slower
  on another A100. The one we published in its place came from timing four plans on the card, which the
  program doesn't do.

## What is next

Full-size runs with this program, the big word table as part of the plan, finished files judged on held-out jobs, and speed as part of the plan.

## In this repository

| Path | What it is |
|---|---|
| [`src/wicktrim/`](src/wicktrim) | the command: the steps, the measuring and the report |
| [`src/wicktrim/scripts/`](src/wicktrim/scripts/README.md) | the method, one script a step. Each can be read, changed and run by itself |
| [`runs/`](runs/README.md) | the scripts, prices, type lists and raw scores of our published files |
| [`docs/method-to-code.md`](docs/method-to-code.md), [`docs/reproduce.md`](docs/reproduce.md) | where each step is written, and how to repeat our results |
| [`gui/`](gui) | the desktop app |
| [`docs/studies.md`](docs/studies.md) | every study, with its numbers |
| [`docs/results.json`](docs/results.json), [`tools/figure.py`](tools/figure.py) | the figure's numbers, and the script that draws it |
| [`tools/rebuild_plans.py`](tools/rebuild_plans.py), [`tools/gguf_types.py`](tools/gguf_types.py) | rebuild our plans and compare them with the published files; list the types in any GGUF |
| [`tests/`](tests) | `python -m pytest` |

## Contributing

Results help most: open an issue with the `report.json` of your run, whether it won or lost. For code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

```bibtex
@techreport{wicktrim2026,
  title  = {WickTrim: Cuts and Bits from One Byte Budget},
  author = {{MouseWurX}},
  year   = {2026},
  url    = {https://huggingface.co/spaces/MouseWurX/WickTrim-paper}
}
```

## Acknowledgements

WickTrim stands on [llama.cpp](https://github.com/ggml-org/llama.cpp), which defines the format and writes every file, and on the ideas of
[YAQA](https://arxiv.org/abs/2505.22988), [RCO](https://arxiv.org/abs/2605.00649), [GSQ](https://arxiv.org/abs/2604.18556) and
[NariQ](https://arxiv.org/abs/2611.26157). [CREDITS.md](CREDITS.md) says what came from where.

## License

GPL-3.0-or-later. The app in `gui/` is GPL-3.0-only, because [Lightsmith](https://github.com/MouseWurX/Lightsmith) is, whose look it uses. A model file you make stays under
the licence of the model it came from.
