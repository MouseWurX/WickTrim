# All the results

The graphs on [the first page](../README.md) show our best file at each size beside the other makers' files. This page has the rest: the files that lost or broke, and what each study found.
The "error" of the first page is the KLD here.

Mean KL divergence (KLD) from the full BF16 model on wikitext-2's test part. Lower is closer. Every llama.cpp file was made from the
same weights with an importance matrix.

| Model | Size | WickTrim | llama.cpp | Outcome |
|---|---|---|---|---|
| Qwen 4 35B-A3B | 26.09 GB (IQ3_XXS) | **0.110** | 0.266 at 25.82 GB | better, no slower |
| Qwen 4 35B-A3B | 31.07 GB (IQ4_XS) | **0.048** | 0.098 at 30.85 GB | better, 98% of the speed |
| Qwen 4 35B-A3B | 33.74 GB (Q4_K_M) | **0.036** | 0.082 at 33.29 GB | better, no slower |
| Qwen 4 35B-A3B | 36.97 GB (Q5_K_M) | **0.031** | 0.044 at 36.81 GB | better, but slower: 96% |
| Qwen 4 35B-A3B | 24.08 GB (IQ2_M) | **0.183** | 0.374 at 24.11 GB, with our small matrices | better, same speed |
| Qwen 4 35B-A3B | 25.09 GB (Q2_K) | **0.140** | 0.365 at 25.41 GB, the same | better, but slower: 95% |
| Qwen 4 35B-A3B | 27.24 GB (IQ3_S) | **0.086** | 0.169 at 27.64 GB, the same | better, 99% of the speed |
| Qwen 4 35B-A3B | 29.40 GB (Q3_K_M) | **0.058** | 0.148 at 29.16 GB, the same | better, but slower: 92% |
| Qwen 4 35B-A3B Uncensored | 25.82 GB (IQ3_XXS) | **0.162** | 0.268 | better, same speed |
| Qwen 4 35B-A3B Uncensored | 30.85 GB (IQ4_XS) | **0.066** | 0.096 | better, but writes at 92% to 99% of the speed, by card |
| Muse Glimmer 1.5 30B, first 3-bit file | 11.50 GB (IQ3_XXS) | **0.068** | 0.105 | better, on the second try (the first: 0.345). Since replaced |
| Muse Glimmer 1.5 30B, new plan | 11.50 GB (IQ3_XXS) | **0.071** | 0.107 | better. This text helped with the plan. Released after one more step, and since replaced by a file that was scored [on fresh text](#against-gsq-rco) only |
| Muse Glimmer 1.5 30B | 14.10 GB (Q3_K_M) | **0.023** | 0.063 at 13.86 GB | better, 98% of the speed. This text helped with the plan: see [the fresh scores](#against-gsq-rco) |
| Muse Glimmer 1.5 30B | 16.94 GB (Q4_K_M) | **0.008** | 0.017 | better, 54 against 52 tokens a second |
| Muse Glimmer 1.5 30B | 19.81 GB (Q5_K_M) | **0.003** | 0.005 | better, 48 against 46 tokens a second |
| Muse Glimmer 1.5 30B | 15.26 GB (IQ4_XS) | **0.015** | 0.022 | better here, 99% of the speed. This text helped with the plan: on fresh text it is **worse** on Wikipedia than [Xylolabs' regular IQ4_XS file](#against-gsq-rco) |
| Muse Glimmer 1.5 30B, slower plan | 15.26 GB (IQ4_XS) | **0.014** | 0.022 | **failed on speed**: closer, but 89% of the speed; not published |
| Muse Glimmer 1.5 30B, first try | 15.26 GB (IQ4_XS) | 0.125 | **0.022** | **worse**, made before we checked prices on real layers |
| Nemotron-Labs Cascade 3 30B-A3B | 17.98 GB (MXFP4 experts) | **0.053** | 0.075 | better, same speed; rounding only |
| Nemotron-Labs Cascade 3 30B-A3B | 18.90 GB (IQ4_NL experts) | **0.037** | 0.040 | better; rounding only |
| Nemotron-Labs Cascade 3 30B-A3B | 22.57 GB (Q5_0 experts) | 0.032 | 0.032 | level here, 9% closer on code (0.0121 against 0.0133), same speed |
| Nemotron-Labs Cascade 3 30B-A3B, plan only | 17.98 GB (MXFP4 experts) | 0.074 | 0.074 | tie |
| Nemotron-Labs Cascade 3 30B-A3B | 17.00 GB (mixed experts) | **0.078** | none of this size | better than the public files we found, same speed |
| Nemotron-Labs Cascade 3 30B-A3B | 16.00 GB (mixed experts) | **0.098** | none of this size | better than the public file we found, same speed |
| Nemotron-Labs Cascade 3 30B-A3B | 15.19 GB (mixed experts) | **0.113** | none of this size | no public file to compare with |
| Nemotron-Labs Cascade 3 30B-A3B | 14.31 GB | **0.125** | none of this size; 0.572 for our own plain mix | better than the mix, same speed |
| Nemotron-Labs Cascade 3 30B-A3B | 11.97 GB | 1.071 | 1.565 at 10.64 GB | **broken**, fails a simple question; removed |
| NemoChonk Nano 95B-A7B Preview | 29.83 GB (IQ2_XXS) | **0.094** | 0.585 at 28.72 GB, for a plain mix we made | better, same speed. A weak yardstick: see the rivals below |
| NemoChonk Nano 95B-A7B Preview | 39.99 GB (IQ3_XXS) | **0.029** | 0.090 for the same types | better, from our rounding alone |
| NemoChonk Nano 95B-A7B Preview | 45.92 GB (IQ3_M) | **0.016** | none of this size | see the rivals below |
| Qwen3 0.6B, first quick run of this program | 0.35 GB (IQ3_XXS) | **0.357** | 0.770 | **broken**, fails a simple question |
| Qwen3 0.6B, with the output head and embeddings planned | 0.35 GB (IQ3_XXS) | **0.218** | 0.770 | better, no slower |
| Qwen3 0.6B, every part tested. Read inside a chat turn, so don't compare it with the other rows | 0.35 GB | **0.049** | 0.081 from llama.cpp's planner | closer, but slower: just under 90% of the fastest rival's speed ([study 49](studies.md#49-the-program-start-to-finish-on-a-whole-small-model)) |
| The same, planned on all seven kinds of text | 0.35 GB | **0.052** | 0.080 from llama.cpp's planner | closer, but slower: 77% to 86% of the speed of the three fastest rivals ([study 54](studies.md#54-the-program-on-all-seven-kinds-of-text)) |
| Qwen3 0.6B, from one pasted line on a rented card. Read inside a chat turn too | 0.37 GB | **0.036** | 0.063 from llama.cpp's planner | better, same speed ([study 55](studies.md#55-from-one-pasted-line-on-a-rented-card)) |
| Qwen3 0.6B, with the stop check, planned for code too | 0.35 GB (IQ3_XXS) | **0.270** | 0.801 | better than this file; slower than the one from llama.cpp's planner |

llama.cpp's Qwen 4 files gain from the same small matrices too. With them, and at our files' bytes, they score 0.235, 0.087 and 0.041 at IQ3_XXS, IQ4_XS and
Q5_K_M, so ours are still 53%, 45% and 23% closer. At Q4_K_M theirs scores 0.075, in a file 0.25 GB smaller than ours. Those files also
wrote 3% to 11% faster than ours
([study 24](studies.md#24-qwen-4-with-better-joining-matrices)).

The 14.31 GB Cascade file is measured against the better of two plain mixes we made from standard types. The larger 17.98 GB llama.cpp
file is still closer to the full model than it is. The rounding did the work there, and what the plan adds is unknown
([study 17](studies.md#17-cascade-3-at-14-gb)). And our 17.98 GB file is beaten by a stock choice 0.9 GB larger: with experts
at IQ4_NL, llama.cpp's file scores 0.040 and ours 0.037 ([study 28](studies.md#28-cascade-3-with-iq4_nl-experts)).

llama.cpp's own planner reached 0.463 at the size of the first two Qwen3 rows, and its file answered the question. In the last row it reached 0.469 and its file
did not. There our file writes at 80% to 84% of its speed ([study 36](studies.md#36-the-program-with-the-stop-check)).

## Against GSQ-RCO

GSQ rounding with RCO's choice of types is the strongest rival we know of, and two groups publish files made with it: ISTA DASLab, who made both methods, and Xylolabs. Unsloth's files, and Xylolabs' regular ones, are in the tables too. At 3 bits, except where it says so:

| Model | WickTrim against | KLD, wikitext-2 | KLD, source code | |
|---|---|---|---|---|
| Qwen 4 35B-A3B | ISTA DASLab, the same room on the card | **0.107** against 0.117 | 0.131 against 0.128 | about level |
| Qwen 4 35B-A3B | Xylolabs, the same size of model part | **0.107** against 0.140 | **0.131** against 0.147 | better, but ours takes 0.4 GB more on the card |
| Qwen 4 35B-A3B | Xylolabs, their next size, 0.7 GB more on the card | 0.107 against 0.105 | 0.131 against **0.117** | level on wikitext, worse on code |
| Qwen 4 35B-A3B, four more sizes | ISTA DASLab, the same room on the card | 9% to 18% less | 18% less at one size, about level at three | better on wikitext |
| Qwen 4 35B-A3B, three of them | Xylolabs, 0.5 to 0.6 GB more on the card | level | 10% to 15% more | worse on code |
| Qwen 4 35B-A3B, 24.08 to 29.40 GB | Unsloth, 0.7 to 0.9 GB less on the card | 4% to 20% less | 5% to 26% more | better on wikitext, worse on code |
| Qwen 4 35B-A3B, 24.08 and 25.09 GB | Unsloth, 0.2 and 0.3 GB more on the card | 16% and 10% more | 46% and 42% more | worse |
| Qwen 4 35B-A3B, 31.07 GB | Xylolabs' regular Q3_K_M, the same room on the card | 8% less | level | better on wikitext |
| Muse Glimmer 1.5 30B, first file | ISTA DASLab, the same room on the card | **0.068** against 0.074 | **0.057** against 0.060 | better |
| Muse Glimmer 1.5 30B, first file | Xylolabs, the same file size | 0.068 against **0.064** | 0.057 against **0.050** | worse |

Glimmer's plans had used scores on those same texts, and NemoChonk's too. So we scored both again on three texts that no plan or rounding of ours has read
([study 34](studies.md#34-two-files-on-fresh-text), [46](studies.md#46-new-plans-and-a-bigger-importance-matrix-for-glimmer) for our 14.10 GB Glimmer file, [48](studies.md#48-glimmer-with-our-rounding-and-half-the-stretch) for the 10.67 and 11.50 GB ones, and [42](studies.md#42-every-maker-on-fresh-text) for the other sizes, Unsloth's files and Xylolabs' regular ones, which are their own mix of llama.cpp's types and not labelled GSQ-RCO). For these two models, go by this table:

| Model | WickTrim against | KLD, Wikipedia 2026 | KLD, C code | KLD, other code | |
|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B, 10.67 GB | ISTA DASLab, 0.1 GB less on the card | **0.108** against 0.169 | **0.084** against 0.163 | **0.091** against 0.189 | better |
| Muse Glimmer 1.5 30B, 10.67 GB | Xylolabs, the same file size, 0.2 GB less on the card | **0.108** against 0.118 | **0.084** against 0.117 | **0.091** against 0.130 | better |
| Muse Glimmer 1.5 30B, 10.67 GB | Unsloth, 0.1 GB bigger | **0.108** against 0.121 | **0.084** against 0.109 | **0.091** against 0.115 | better |
| Muse Glimmer 1.5 30B, 11.50 GB | ISTA DASLab, 0.2 GB less on the card | **0.079** against 0.107 | **0.062** against 0.111 | **0.066** against 0.128 | better |
| Muse Glimmer 1.5 30B, 11.50 GB | Xylolabs, the same file size, 0.2 GB less on the card | **0.079** against 0.085 | **0.062** against 0.093 | **0.066** against 0.101 | better, most on code |
| Muse Glimmer 1.5 30B, 11.50 GB | Unsloth, the same file size | 0.079 against 0.085 | **0.062** against 0.077 | **0.066** against 0.082 | better on code, level on Wikipedia |
| Muse Glimmer 1.5 30B, 14.10 GB | Xylolabs, the same file size | 0.034 against **0.031** | **0.026** against 0.035 | **0.032** against 0.038 | worse on Wikipedia, better on code |
| Muse Glimmer 1.5 30B, 14.10 GB | Unsloth, the same file size | **0.034** against 0.036 | **0.026** against 0.036 | **0.032** against 0.039 | better |
| Muse Glimmer 1.5 30B, 15.26 GB | Xylolabs' regular IQ4_XS, the same file size | 0.024 against **0.020** | **0.031** against 0.034 | 0.034 against 0.035 | worse on Wikipedia, better on C code, level on other code |
| Muse Glimmer 1.5 30B, 15.26 GB | Unsloth, 0.4 GB bigger | 0.024 against 0.024 | 0.031 against **0.024** | 0.034 against **0.025** | level on Wikipedia, worse on code |
| Muse Glimmer 1.5 30B, 16.94 GB | Xylolabs' regular Q4_K_M, the same file size, 0.2 GB less on the card | **0.011** against 0.013 | **0.015** against 0.021 | **0.017** against 0.021 | better |
| Muse Glimmer 1.5 30B, 19.81 GB | Xylolabs' regular Q5_K_M, 0.6 GB smaller | **0.005** against 0.006 | **0.006** against 0.010 | **0.006** against 0.010 | better, and bigger |
| Muse Glimmer 1.5 30B, 19.81 GB | Unsloth, 0.6 GB smaller | **0.005** against 0.007 | **0.006** against 0.008 | **0.006** against 0.008 | better, and bigger |
| Muse Glimmer 1.5 30B, first 11.50 GB file, since replaced | Xylolabs, the same file size | 0.101 against **0.085** | 0.102 against **0.093** | 0.117 against **0.101** | worse |
| NemoChonk Nano 95B-A7B | Xylolabs, 1.6 GB smaller | **0.114** against 0.133 | **0.200** against 0.838 | **0.160** against 0.526 | better |
| NemoChonk Nano 95B-A7B, 27.32 GB | Xylolabs, 0.9 GB bigger | **0.128** against 0.133 | **0.215** against 0.838 | **0.171** against 0.526 | better; picked on these texts |
| NemoChonk Nano 95B-A7B, 39.99 GB | Xylolabs, 1.4 GB bigger | **0.032** against 0.037 | **0.076** against 0.079 | **0.057** against 0.060 | better, narrowly on code |
| NemoChonk Nano 95B-A7B, 39.99 GB | Unsloth, 1.4 GB bigger | **0.032** against 0.051 | **0.076** against 0.089 | **0.057** against 0.061 | better |
| NemoChonk Nano 95B-A7B, 39.99 GB | Unsloth, 1.7 GB smaller | **0.032** against 0.059 | **0.076** against 0.104 | **0.057** against 0.073 | better, and bigger |
| NemoChonk Nano 95B-A7B, 39.99 GB | Xylolabs' regular IQ3_XXS, 0.6 GB bigger | **0.032** against 0.096 | **0.076** against 0.196 | **0.057** against 0.145 | better |
| NemoChonk Nano 95B-A7B, 45.92 GB | Xylolabs, 1.7 GB smaller | **0.019** against 0.023 | **0.048** against 0.054 | **0.035** against 0.042 | close to a tie, for the size |
| NemoChonk Nano 95B-A7B, 45.92 GB | Xylolabs, 3.9 GB bigger | 0.019 against **0.008** | 0.048 against **0.015** | 0.035 against **0.012** | worse |
| NemoChonk Nano 95B-A7B, 45.92 GB | Unsloth, 4.0 GB bigger | 0.019 against **0.009** | 0.048 against **0.015** | 0.035 against **0.010** | worse |

We chose our three smallest Glimmer files by these scores, and the last scaling step of the 10.67 and 11.50 GB ones too, so small leads may be partly luck.
Near 12.4 GB, Xylolabs' GSQ-RCO file is the closest Glimmer file we've scored. Ours of that size has the same split as the 14.10 GB one, better on code and worse on Wikipedia, and is not released ([study 40](studies.md#40-glimmer-planned-again-at-three-sizes)). Our 33.99 GB NemoChonk file scores 0.071, 0.144 and 0.108. Xylolabs' files of 32.4 and 37.0 GB score 0.087 and 0.056 on Wikipedia, but 3 to 5 times as much as ours on code.
[Study 42](studies.md#42-every-maker-on-fresh-text) has all 41 files.

So we are comparable to the best public files: ahead of some and behind others. All the files we scored are in studies
[29](studies.md#29-glimmer-beside-public-gsq-rco-files), [30](studies.md#30-qwen-4-beside-public-gsq-rco-files), 33, 34, [35](studies.md#35-four-more-sizes-of-qwen-4), 37, [38](studies.md#38-three-bigger-sizes-of-nemochonk), [40](studies.md#40-glimmer-planned-again-at-three-sizes), 41, 42, [45](studies.md#45-every-maker-on-qwen-4), 46 and 48. The Qwen 4 rows gave every file the same 8-bit word table, so ours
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
are in studies [19](studies.md#19-against-ista-daslabs-gsq-rco-file) and [24](studies.md#24-qwen-4-with-better-joining-matrices).

**Most of their lead came from one small group of tensors that WickTrim didn't plan**, the joining matrices (`hc_*`). Our first file kept them at
IQ3_XXS in 0.13 GB, as llama.cpp's recipe does, and theirs at Q8_0 in 0.36 GB. With their joining matrices put into our file, its KLD fell from 0.161 to
0.109 on wikitext, and from 0.189 to 0.133 on code. That was a mixed test file ([study 22](studies.md#22-which-part-makes-the-difference)). Our new files do the
same with matrices made from Qwen's own weights. Seeing it in their file is how we found it.

## What each study found

| Study | What we asked | Outcome | What we found |
|---|---|---|---|
| [Rounding on trellis codes](studies.md#1-better-rounding-on-trellis-codes) | Does it help to weigh a weight's error from its output side too? | **better** | 10 to 21% closer, given enough text |
| [A type for each part](studies.md#2-a-type-for-each-part) | Does a planned mix beat a fixed recipe? | **better** | 38% and 47% closer, but no more jobs passed |
| [Cuts and bits on one budget](studies.md#3-cuts-and-bits-on-one-budget) | Is it worth dropping experts to pay for bits? | **estimate only** | nothing was built |
| [Same format, different planner](studies.md#4-same-format-different-planner) | Is it the format or the plan? | **better** | the plan: a third of the drift with the same codes and bytes |
| [Healing](studies.md#5-healing-the-squeezed-file) | Can a squeezed file be tuned back? | **better** | a little, mostly on the text it practised on. Dropped with the format |
| [Keep, cut or fold experts](studies.md#6-keep-cut-or-fold-experts) | Fewer experts with more bits each? | **worse** | keeping all 256 at 2 bits won by almost 3 times |
| [Trellis codes on a large model](studies.md#7-trellis-codes-on-a-large-model) | Does a special format pay off at 35B? | **tie** | only two layers were changed. We left it because only our engine reads it |
| [Qwen 4 35B-A3B Uncensored](studies.md#8-plain-gguf-mixture-of-experts) | Does the plan work in plain GGUF? | **better** | about a third closer at 3 and 4 bits. The 4-bit file writes slower |
| [Glimmer 1.5, first try](studies.md#9-plain-gguf-dense-first-try) | And on a dense model? | **worse** | 3 to 6 times further than stock. The prices were wrong |
| [Glimmer 1.5, corrected](studies.md#13-plain-gguf-dense-corrected-prices) | Do prices checked on real layers fix it? | **better** | 35% closer at 3 bits |
| [Cascade 3](studies.md#10-plain-gguf-awkward-shapes) | And where few types fit? | **tie, broken** | one file of each |
| [Cascade 3 at 14 GB](studies.md#17-cascade-3-at-14-gb) | Do real prices and rounding fix it? | **better** | 78% closer than our own plain mix of that size. The rounding did it |
| [Qwen 4 35B-A3B, four sizes](studies.md#18-qwen-4-at-four-sizes) | Does it hold from 3 to 5 bits? | **better** | 40%, 36%, 41% and 22% closer. The last three write 3% to 6% slower |
| [Against ISTA DASLab's GSQ-RCO file](studies.md#19-against-ista-daslabs-gsq-rco-file) | Are we ahead of the best rival? | **worse** | our plan, without rounding, drifts 19% more at the same size |
| [Their file, our tables](studies.md#20-their-file-with-our-tables) | Where does their lead come from? | **outside the plan** | with the unplanned parts of our file it is about level with ours |
| [Glimmer 1.5, three more sizes](studies.md#21-glimmer-at-three-more-sizes) | Does the fix hold at 4 and 5 bits? | **better, failed on speed** | 52% and 37% closer at Q4_K_M and Q5_K_M sizes. The IQ4_XS size writes 11% slower |
| [Which part makes the difference](studies.md#22-which-part-makes-the-difference) | Which unplanned part gives them the lead? | **the joining matrices** | they take our file from 0.161 to 0.109. The word tables hardly matter |
| [Qwen 4 with better joining matrices](studies.md#24-qwen-4-with-better-joining-matrices) | Does that fix hold at every size? | **better** | 59%, 51%, 56% and 29% closer than llama.cpp. Its files gain from the fix too, but less |
| [Fewer bits for rows read least](studies.md#23-fewer-bits-for-rows-read-least) | Can the word table mix 8 and 2 bits? | **no gain** yet | a small cost in drift, but the plain 4-bit table is smaller and as good |
| [Learned rounding](studies.md#11-learned-rounding) | Better codes at the same types and bytes? | **better** | another 10% on wikitext. On code, about the size of the error |
| [Tuning with forward passes](studies.md#12-tuning-with-forward-passes) | Can the finished file be tuned cheaply? | **no gain** | 4% closer on a small model, nothing on Qwen 4 |
| [This program](studies.md#14-the-program-start-to-finish) | Does it all run as one program? | **broken** | the closest of three files, and the program caught its fault |
| [Cascade 3, rounding only](studies.md#26-cascade-3-with-rounding-only) | Does our rounding help llama.cpp's own types? | **better, tie** | 30% closer with 4-bit experts. With 5-bit ones, level on wikitext and 9% closer on code |
| [Glimmer 1.5, a faster plan](studies.md#27-glimmer-at-iq4_xs-size-with-a-faster-plan) | Can the slow size be made fast? | **better** | 31% closer at 99% of the speed |
| [Cascade 3 with IQ4_NL experts](studies.md#28-cascade-3-with-iq4_nl-experts) | Is our 18 GB file the best near its size? | **better**, but | our rounding helps there too, but a stock file 0.9 GB larger beats our 18 GB one |
| [Cascade 3 at in-between sizes](studies.md#31-cascade-3-at-in-between-sizes) | Can finished files be mixed into new sizes? | **better** | 22% to 38% closer than public files of 16 and 17 GB, with nothing rounded again |
| [The same mix at 18 GB](studies.md#32-the-same-mix-at-18-gb) | Does mixing beat one type for all experts? | **no gain** | 6% further on wikitext than our 18 GB file, level on code |
| [Glimmer beside public GSQ-RCO files](studies.md#29-glimmer-beside-public-gsq-rco-files) | Are we ahead on a second model? | **better** and **worse** | 8% closer than ISTA DASLab's, 6% further than Xylolabs' |
| [NemoChonk at 2 bits](studies.md#33-nemochonk-at-2-bits) | Does it work on a 95B model? | **better** | 66% closer on code than Xylolabs' file, for 1.6 GB more. On wikitext 12%, which we call about level |
| [Two files on fresh text](studies.md#34-two-files-on-fresh-text) | Do the scores hold on text no plan has read? | **better** and **worse** | NemoChonk holds up. Glimmer falls further behind Xylolabs' file |
| [NemoChonk with smaller types outside the experts](studies.md#37-nemochonk-with-smaller-types-outside-the-experts) | Can the parts outside the experts shrink? | **better** | 2.5 GB saved for 7% to 12% more drift; still closer than Xylolabs' bigger file |
| [Three bigger sizes of NemoChonk](studies.md#38-three-bigger-sizes-of-nemochonk) | Does it hold at 3 bits? | **better** at 40 GB | 4% to 13% closer than Xylolabs' file, 1.4 GB smaller |
| [What Glimmer's parts really cost](studies.md#39-what-glimmers-parts-really-cost) | Why did Xylolabs' Glimmer file beat ours? | the prices | wrong between attention and feed-forward. A new plan is 14% closer before rounding |
| [Glimmer planned again](studies.md#40-glimmer-planned-again-at-three-sizes) | Does the new plan win? | **better** and **worse** | 21% to 25% closer than Xylolabs' files on C code, 11% to 33% further on Wikipedia |
| [Forward tune on Glimmer](studies.md#41-forward-tune-on-the-remade-glimmer-file) | Can the finished file be tuned after all? | **better** | 11% closer on Wikipedia, 2% and 4% on code, at the same bytes and speed |
| [Every maker on fresh text](studies.md#42-every-maker-on-fresh-text) | Where do we stand beside everyone? | **better** and **worse** | Glimmer won at 16.9 and 19.8 GB and lost Wikipedia at 11.5 GB (since fixed) and 15.3 GB. NemoChonk wins up to 40 GB. Rivals' 50 GB files are far closer than our biggest |
| [Where Glimmer's Wikipedia loss comes from](studies.md#43-where-glimmers-wikipedia-loss-comes-from) | Is it the plan or the rounding? | the rounding | ours added 19% on Wikipedia, and Xylolabs' took off 11% |
| [Glimmer rounded again](studies.md#44-glimmer-rounded-again-with-more-varied-text) | Does more varied text fix it? | **no gain** | level on Wikipedia after a quarter of the layers, so we stopped |
| [Every maker on Qwen 4](studies.md#45-every-maker-on-qwen-4) | And on Qwen 4, with Unsloth's files? | **better** and **worse** | closest for its size on wikitext at all eight sizes. On code, smaller Unsloth files beat our five smallest |
| [New plans and a bigger matrix for Glimmer](studies.md#46-new-plans-and-a-bigger-importance-matrix-for-glimmer) | Can a better plan do without our rounding? | **better**, **level** | the closest files on average at 10.7 and 11.5 GB, with ordinary rounding. At 14.1 GB no better than the file we had |
| [Rows stretched back to full length](studies.md#47-rows-stretched-back-to-full-length) | Our rounding leaves 2- and 3-bit rows short. Does putting the length back help? | **mixed** | 12% less drift on one old Glimmer file, 1% on three NemoChonk files, 4% to 37% **more** on eight Qwen 4 and Cascade files |
| [Glimmer with our rounding and half the stretch](studies.md#48-glimmer-with-our-rounding-and-half-the-stretch) | Does our rounding help the new plans after all? | **better** | 11% and 12% less drift on average, all of it on code. Without the stretch, **worse** on Wikipedia |
| [The program on a whole small model](studies.md#49-the-program-start-to-finish-on-a-whole-small-model) | Does the program, testing every part, beat other makers' files by itself? | **better** | 39% and 42% less drift than llama.cpp's own planner on Qwen3 0.6B at 346 MB, on two texts. 10% slower than the fastest file |
| [The program on all seven kinds of text](studies.md#54-the-program-on-all-seven-kinds-of-text) | And with medicine, science, math, tool calls and long chats too? | **better** | 43% less drift than llama.cpp's own planner on the same model at the same size, ahead on all seven. It writes at 77% to 86% of the speed of the three fastest files, under our bar of 90% |
| [From one pasted line, on a rented card](studies.md#55-from-one-pasted-line-on-a-rented-card) | Can anybody run the whole method on a rented machine? | **better** | 52% less drift than llama.cpp's own planner and 66% less than Unsloth's file on Qwen3 0.6B at 368 MB, over seven texts, at the same speed |
| [Qwen 4 beside public GSQ-RCO files](studies.md#30-qwen-4-beside-public-gsq-rco-files) | And with two makers on Qwen 4? | **better**, **level** and **worse** | closer at the same size, level with ISTA DASLab's at the same room on the card, behind Xylolabs' next size on code |
| [Four more sizes of Qwen 4](studies.md#35-four-more-sizes-of-qwen-4) | Does it hold between 2 and 4 bits? | **better** | 49% to 62% closer than llama.cpp's files, two of them slower. Xylolabs' slightly bigger files are closer on code |
| [This program, head and embeddings planned](studies.md#25-the-program-with-the-head-and-embeddings-planned) | Do the parts outside the layers belong in the plan? | **better** | 39% closer than the first run, on a 0.6B model where they are half the file |
| [Mixed types on a cut model](studies.md#15-mixed-types-on-a-cut-model) | Can a few sensitive parts carry a 2-bit file? | **better** | with a mix chosen by hand. A simple picker was **worse** |
| [The n-gram table](studies.md#16-the-n-gram-table) | Can Qwen 4's word table shrink? | **worse** | when rows are dropped. Fewer bits is a trade: 5.1 GB for 0.054 KLD |

[studies.md](studies.md) has the tables. The [paper](https://huggingface.co/spaces/MouseWurX/WickTrim-paper) has the setup of each.

## Models

The pages and files were renamed on 26 December 2026: `Wicked-`, the model, its size in weights, the active ones if it has experts, the size of the file and its type. The files are the same ones, and the studies call them by the names they had then. Match them by size and type.

| Model | Files | Size |
|---|---|---|
| [Qwen 4 35B-A3B](https://huggingface.co/MouseWurX/Wicked-Qwen4-35B-A3B-GGUF) | eight sizes with learned rounding; the earlier Uncensored files are in [the page's history](https://huggingface.co/MouseWurX/Wicked-Qwen4-35B-A3B-GGUF/tree/9569a501130546c9f4f009e5a29ca1a041265f5b) | 24.08, 25.09, 26.09, 27.24, 29.40, 31.07, 33.74 and 36.97 GB, with the word table, which can stay in main memory |
| [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF) | six sizes with learned rounding; the two smallest are also scaled half-way back to length | 10.67, 11.50, 14.10, 15.26, 16.94 and 19.81 GB |
| [Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/MouseWurX/Wicked-Cascade3-30B-A3B-GGUF) | seven sizes with learned rounding; the earlier 17.98 GB file that tied is on the same page | 14.31, 15.19, 16.00, 17.00, 17.98, 18.90 and 22.57 GB |
| [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF) | five sizes with learned rounding | 27.32, 29.83, 33.99, 39.99 and 45.92 GB |
