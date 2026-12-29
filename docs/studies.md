# Every study so far

All the tests behind WickTrim: what worked, what tied and what failed. The numbers are the ones
in the [technical report](https://huggingface.co/spaces/MouseWurX/WickTrim-paper), which has the full setup of each and
names the result file behind it. Studies 14, 25 and 36 were made with the program in this repository, study 49 with its next version ([a draft](https://github.com/MouseWurX/WickTrim/pull/24)), and
studies 50 to 52, 56 and 57 with test scripts on our own computers. The others used the same method, or an earlier form of it, mostly on rented cards.

KLD is the mean KL divergence of the next-word odds from the full model, unless a table says median. Lower is closer.
Compare numbers only inside one table: the texts and lengths differ between studies.

| # | Study | Model | Date (2026) | Outcome |
|---|---|---|---|---|
| 1 | [Better rounding on trellis codes](#1-better-rounding-on-trellis-codes) | Qwen3 0.6B | 28 Nov | **better**, in a format we have since dropped |
| 2 | [A type for each part](#2-a-type-for-each-part) | Qwen3-4B | 27 to 28 Nov | **better**, no gain in jobs |
| 3 | [Cuts and bits on one budget](#3-cuts-and-bits-on-one-budget) | Inkling 2 Mini | 30 Nov | **estimate only** |
| 4 | [Same format, different planner](#4-same-format-different-planner) | Qwen3.5 4B | 1 to 4 Dec | **better**: the plan made the difference |
| 5 | [Healing the squeezed file](#5-healing-the-squeezed-file) | Qwen3.5 4B | 1 to 4 Dec | **better** by a little on text; dropped with the format |
| 6 | [Keep, cut or fold experts](#6-keep-cut-or-fold-experts) | Qwen3.6 35B-A3B | 8 Dec | cutting and folding were both **worse** than keeping all |
| 7 | [Trellis codes on a large model](#7-trellis-codes-on-a-large-model) | Qwen 4 35B-A3B | 21 Dec | **tie**, with two layers changed |
| 8 | [Plain GGUF, mixture of experts](#8-plain-gguf-mixture-of-experts) | Qwen 4 35B-A3B | 21 Dec | **better** at 3 and 4 bits; the 4-bit file is slower |
| 9 | [Plain GGUF, dense: first try](#9-plain-gguf-dense-first-try) | Muse Glimmer 1.5 30B | 21 Dec | **worse** at 3 and 4 bits |
| 10 | [Plain GGUF, awkward shapes](#10-plain-gguf-awkward-shapes) | Nemotron-Labs Cascade 3 30B | 21 Dec | a **tie** and a **broken** file |
| 11 | [Learned rounding](#11-learned-rounding) | Qwen3 0.6B, Qwen 4 35B-A3B | 22 Dec | **better** at the same types and bytes |
| 12 | [Tuning with forward passes](#12-tuning-with-forward-passes) | Qwen3.5 4B, Qwen 4 35B-A3B | 22 Dec | **better** by a little on the small model, **no gain** on the large one |
| 13 | [Plain GGUF, dense: corrected prices](#13-plain-gguf-dense-corrected-prices) | Muse Glimmer 1.5 30B | 22 Dec | **better** at 3 bits |
| 14 | [The program, start to finish](#14-the-program-start-to-finish) | Qwen3 0.6B | 22 Dec | **broken**, though the closest of three |
| 15 | [Mixed types on a cut model](#15-mixed-types-on-a-cut-model) | a 60% cut of Qwen3.8-Flash-Next | 24 to 27 Nov | **better** by hand, **worse** with a simple picker |
| 16 | [The n-gram table](#16-the-n-gram-table) | Qwen 4 35B-A3B | | dropping rows was **worse**; fewer bits is a trade |
| 17 | [Cascade 3 at 14 GB](#17-cascade-3-at-14-gb) | Nemotron-Labs Cascade 3 30B | 22 Dec | **better** than a plain mix of the same size |
| 18 | [Qwen 4 at four sizes](#18-qwen-4-at-four-sizes) | Qwen 4 35B-A3B | 22 Dec | **better** at all four; three of them write slower |
| 19 | [Against ISTA DASLab's GSQ-RCO file](#19-against-ista-daslabs-gsq-rco-file) | Qwen 4 35B-A3B | 22 Dec | **worse** |
| 20 | [Their file with our tables](#20-their-file-with-our-tables) | Qwen 4 35B-A3B | 22 Dec | their lead shrinks to about nothing |
| 21 | [Glimmer at three more sizes](#21-glimmer-at-three-more-sizes) | Muse Glimmer 1.5 30B | 22 Dec | **better** at two; the third **failed on speed** |
| 22 | [Which part makes the difference](#22-which-part-makes-the-difference) | Qwen 4 35B-A3B | 22 Dec | the joining matrices explain the gap of study 19 |
| 23 | [Fewer bits for rows read least](#23-fewer-bits-for-rows-read-least) | Qwen 4 35B-A3B | 22 Dec | **no gain** yet over a plain 4-bit table |
| 24 | [Qwen 4 with better joining matrices](#24-qwen-4-with-better-joining-matrices) | Qwen 4 35B-A3B | 22 Dec | **better** at all four sizes; the 5-bit file writes slower |
| 25 | [The program, with the head and embeddings planned](#25-the-program-with-the-head-and-embeddings-planned) | Qwen3 0.6B | 23 Dec | **better**, on a small model |
| 26 | [Cascade 3 with rounding only](#26-cascade-3-with-rounding-only) | Nemotron-Labs Cascade 3 30B | 22 Dec | **better** at 18 GB; at 23 GB a **tie** on wikitext and 9% closer on code |
| 27 | [Glimmer at IQ4_XS size with a faster plan](#27-glimmer-at-iq4_xs-size-with-a-faster-plan) | Muse Glimmer 1.5 30B | 22 Dec | **better**, and fast enough |
| 28 | [Cascade 3 with IQ4_NL experts](#28-cascade-3-with-iq4_nl-experts) | Nemotron-Labs Cascade 3 30B | 22 Dec | **better** for our rounding; llama.cpp's IQ4_NL beats our 17.98 GB file for 0.9 GB more |
| 29 | [Glimmer beside public GSQ-RCO files](#29-glimmer-beside-public-gsq-rco-files) | Muse Glimmer 1.5 30B | 23 Dec | **better** than ISTA DASLab's, **worse** than Xylolabs' |
| 30 | [Qwen 4 beside public GSQ-RCO files](#30-qwen-4-beside-public-gsq-rco-files) | Qwen 4 35B-A3B | 23 Dec | **better** at the same size of model part, **level** with ISTA DASLab's at the same room on the card, **worse** on code than Xylolabs' next size |
| 31 | [Cascade 3 at in-between sizes](#31-cascade-3-at-in-between-sizes) | Nemotron-Labs Cascade 3 30B | 23 Dec | **better** than public files of 16 and 17 GB; released |
| 32 | [The same mix at 18 GB](#32-the-same-mix-at-18-gb) | Nemotron-Labs Cascade 3 30B | 23 Dec | **no gain** over our 17.98 GB file |
| 33 | [NemoChonk at 2 bits](#33-nemochonk-at-2-bits) | NemoChonk Nano 95B-A7B | 23 Dec | **better** on code than both rivals' 2-bit files; about level with Xylolabs' on wikitext |
| 34 | [Two files on fresh text](#34-two-files-on-fresh-text) | Muse Glimmer 1.5 30B, NemoChonk Nano 95B-A7B | 23 Dec | NemoChonk **better** than both rivals' 2-bit files; Glimmer **worse** than Xylolabs', **better** than ISTA DASLab's |
| 35 | [Four more sizes of Qwen 4](#35-four-more-sizes-of-qwen-4) | Qwen 4 35B-A3B | 23 Dec | **better** than llama.cpp's at all four, two of them slower; ahead of ISTA DASLab's on wikitext, **worse** on code than Xylolabs' slightly bigger files |
| 36 | [The program with the stop check](#36-the-program-with-the-stop-check) | Qwen3 0.6B | 23 Dec | closer on text and code, but **slower** than the file from llama.cpp's planner |
| 37 | [NemoChonk with smaller types outside the experts](#37-nemochonk-with-smaller-types-outside-the-experts) | NemoChonk Nano 95B-A7B | 23 Dec | **better** than Xylolabs' 2-bit file, and 0.9 GB smaller; released |
| 38 | [Three bigger sizes of NemoChonk](#38-three-bigger-sizes-of-nemochonk) | NemoChonk Nano 95B-A7B | 23 Dec | **better** at 40 GB than two makers' 41.4 GB files; released |
| 39 | [What Glimmer's parts really cost](#39-what-glimmers-parts-really-cost) | Muse Glimmer 1.5 30B | 23 Dec | the prices were wrong inside the layers too; a new plan is **better** by 14% |
| 40 | [Glimmer planned again at three sizes](#40-glimmer-planned-again-at-three-sizes) | Muse Glimmer 1.5 30B | 23 Dec | **better** than Xylolabs' files on code, **worse** on Wikipedia; the 14.1 GB one was released later |
| 41 | [Forward tune on the remade Glimmer file](#41-forward-tune-on-the-remade-glimmer-file) | Muse Glimmer 1.5 30B | 23 Dec | **better**, most on Wikipedia; released, and since replaced |
| 42 | [Every maker on fresh text](#42-every-maker-on-fresh-text) | Muse Glimmer 1.5 30B, NemoChonk Nano 95B-A7B | 23 Dec | Glimmer **better** at 16.9 and 19.8 GB, **worse** on Wikipedia at 11.5 and 15.3 GB. NemoChonk **better** up to 40 GB, close to a tie at 46 GB, and **worse** than rivals' 50 GB files |
| 43 | [Where Glimmer's Wikipedia loss comes from](#43-where-glimmers-wikipedia-loss-comes-from) | Muse Glimmer 1.5 30B | 23 Dec | from our rounding, not our plan |
| 44 | [Glimmer rounded again with more varied text](#44-glimmer-rounded-again-with-more-varied-text) | Muse Glimmer 1.5 30B | 23 Dec | **no gain** on Wikipedia after a quarter of the layers; stopped |
| 45 | [Every maker on Qwen 4](#45-every-maker-on-qwen-4) | Qwen 4 35B-A3B | 24 Dec | **better** on wikitext than any file with the same room on the card or less; **worse** on code than smaller Unsloth files at our five smallest sizes |
| 46 | [New plans and a bigger importance matrix for Glimmer](#46-new-plans-and-a-bigger-importance-matrix-for-glimmer) | Muse Glimmer 1.5 30B | 24 Dec | **better** than Unsloth's and Xylolabs' files on average at 10.7 and 11.5 GB, with ordinary rounding; at 14.1 GB no better than the file we had. All three sizes released; the two smaller ones since replaced |
| 47 | [Rows stretched back to full length](#47-rows-stretched-back-to-full-length) | Glimmer 1.5 30B, NemoChonk Nano 95B-A7B, Qwen 4 35B-A3B, Cascade 3 30B-A3B | 24 Dec | **mixed**: 12% less drift on one old Glimmer file and 1% on three NemoChonk files; 4% to 37% **worse** on four Qwen 4 and four Cascade files; level on six. None released |
| 48 | [Glimmer with our rounding and half the stretch](#48-glimmer-with-our-rounding-and-half-the-stretch) | Muse Glimmer 1.5 30B | 24 Dec | **better**: 11% and 12% less drift on average at 11.5 and 10.7 GB, all of it on code; Wikipedia level. **Worse** on Wikipedia without the stretch. Both released |
| 49 | [The program, start to finish, on a whole small model](#49-the-program-start-to-finish-on-a-whole-small-model) | Qwen3 0.6B | 25 Dec | **better**: 39% and 42% less drift than llama.cpp's own planner at 346 MB, 13% and 16% before our rounding. 10% **slower** than the fastest file of that size. Not published |
| 50 | [Prices from real tests or from a calculation](#50-prices-from-real-tests-or-from-a-calculation) | Qwen3 0.6B | 25 Dec | **better**: with one test a part, 21% less drift than from a simple calculation, and 74% less than Unsloth's files |
| 51 | [Planned expert types against one type for all](#51-planned-expert-types-against-one-type-for-all) | Granite 1B | 25 Dec | **worse**: 2.8% more drift than the plain file, at the two sizes where there is one |
| 52 | [Prices from a squeezed model, and from whole files](#52-prices-from-a-squeezed-model-and-from-whole-files) | Qwen3 0.6B, Granite 1B | 25 Dec | **mixed**: no gain on Qwen3 0.6B; on Granite 3.8% less drift at 2 to 2.5 bits and 2.1% more at 3 to 3.6 |
| 53 | [Dory2.0, every part tested at every size](#53-dory20-every-part-tested-at-every-size) | NVIDIA Nemotron-Labs Dory2.0 4B | 25 to 26 Dec | **better** at 1.5, 1.6 and 2.4 GB; at 1.8, 2.1, 2.7 and 3.0 GB better on average, **worse** on Wikipedia text; 1.3 GB broke down |
| 55 | [From one pasted line, on a rented card](#55-from-one-pasted-line-on-a-rented-card) | Qwen3 0.6B | 26 Dec | **better**: 52% less drift than llama.cpp's own planner, 66% less than Unsloth's file |
| 56 | [A second round of tests, from inside the plan](#56-a-second-round-of-tests-from-inside-the-plan) | Qwen3 0.6B, Granite 1B | 27 to 29 Dec | **better** under 3 bits: in the program itself 4.4% less drift on Qwen3 at 2.8 bits and 13.1% less at 2.3; 7.7% less on Granite at 2.1, level at 2.5; nothing above. Three other ideas from new papers **lost** or gained too little |
| 57 | [Planning from a squeezed start](#57-planning-from-a-squeezed-start) | Qwen3 0.6B, Granite 1B | 28 Dec | **level** with plans from the full weights: from Q8, Q6 and Q5 files within 0.3% on average, from MXFP4 about 1% worse |
| 58 | [Dory2.0 planned at home](#58-dory20-planned-at-home) | NVIDIA Nemotron-Labs Dory2.0 4B | 28 to 29 Dec | **worse** than the plans from the paid test by +16% to +24% at 1.65 to 2.4 GB and +39% at 1.53; without tests it is +195% to +801% |

## 1. Better rounding on trellis codes

Every linear layer at about 2 bits, against the BF16 model on wikitext-2.

| File | Bits a weight | KLD | Same top word |
|---|---|---|---|
| llama.cpp IQ2_XXS | 2.05 | 3.65 | |
| Q2_0 with GPTQ rounding | 2.25 | 1.652 | 45.6% |
| Trellis codes, input side only (LDLQ) | 2.046 | 1.021 | 52.9% |
| Trellis codes, both sides (YAQA) | 2.046 | **0.812** | 58.1% |

Weighing a weight's error from its output side as well as its input side helped by 10 to 21%, once there was enough text.
With too little text it hurt (1.44 against 1.16). Trellis codes run only in our own engine.

## 2. A type for each part

A stock llama.cpp type for each tensor, on the exact size of a stock file. An earlier, simpler score than today's.

| At the size of | Stock | Planned | |
|---|---|---|---|
| Q4_K_M | 0.0473 | **0.0295** | 38% less |
| Q3_K_M | 0.155 | **0.082** | 47% less |

On 65 held-out jobs the closer Q4_K_M-size file passed 8 and stock passed 10. That is inside the noise of one round, and it
is why we don't claim that a closer file does more work.

## 3. Cuts and bits on one budget

The planner's own estimate, not a measurement: at a 2-bit size it preferred to drop 13 of 128 experts and spend the bytes on
the rest (0.00055 against 0.00065 with all of them kept). The cut file was never built. **No cut
chosen by the planner has been measured** (study 6 measured a blunter one), and this program makes none.

The ideas behind this were already out there. [How it relates to other work](method.md#how-it-relates-to-other-work) names whose they are.

## 4. Same format, different planner

Both planned files use the same trellis codes and the same bytes as IQ2_XXS. NARIQ is our own reading of the NariQ paper's
recipe, not Nari Labs' files.

| File | KLD | Median KLD | Same top word | KLD, tool work |
|---|---|---|---|---|
| llama.cpp IQ2_XXS | 0.561 | 0.348 | 68.5% | 1.141 |
| NARIQ plan | 1.044 | 0.562 | 59.5% | 1.302 |
| **WickTrim plan** | **0.336** | **0.172** | **75.6%** | **0.781** |

Same codes, same bytes, a third of the drift: the plan mattered more than the format. The same study tried a rule in place of a
planner (I-quants for sensitive parts, K-quants for the rest); it did worse than stock (0.65 against 0.56).

## 5. Healing the squeezed file

Tuning the trellis files' scales after the squeeze.

| Bits | KLD before, after | KLD on tool work before, after |
|---|---|---|
| 2 | 0.336, 0.321 | 0.781, 0.613 |
| 1.6 | 0.606, 0.566 | 1.005, 0.786 |

It helped most on the kind of text it practised on. Held-out jobs went from 19 to 23 of 65 in one round, inside the noise. Stock
GGUF types have no such scales, so there is no healing step now.

## 6. Keep, cut or fold experts

The same bytes for the experts, spent in three ways. Everything else stays at 8 bits.

| Experts | KLD on wikitext | KLD on lessons |
|---|---|---|
| **All 256 kept at IQ2_XXS** | **0.181** | **0.411** |
| The busiest 128 kept at IQ4_XS | 0.511 | 0.527 |
| 128 folded into their nearest twin, at IQ4_XS | 0.788 | 0.786 |

## 7. Trellis codes on a large model

At IQ3_XXS's size on Qwen 4 35B-A3B Uncensored: KLD 0.316 against stock's 0.320, 161 against 162 tokens a second. A tie. The
trial changed only two layers and copied the rest from stock, so it does not show whether these codes would help the whole model. We
left them that day for another reason: only our own engine reads the files, and plain GGUF runs everywhere.

## 8. Plain GGUF, mixture of experts

Qwen 4 35B-A3B Uncensored. "Own answers" counts only the words the model wrote in tool work.

| File | Size | KLD | Same top word | KLD, own answers | Writing speed |
|---|---|---|---|---|---|
| **WickTrim, 3-bit** | 25.82 GB | **0.1797** | 82.8% | **0.0406** | 159.2 t/s |
| llama.cpp IQ3_XXS | 25.82 GB | 0.2675 | 79.1% | 0.0743 | 159.1 t/s |
| **WickTrim, 4-bit** | 30.85 GB | **0.0661** | 89.7% | **0.0146** | 92% to 99% of stock, by card |
| llama.cpp IQ4_XS | 30.85 GB | 0.0955 | 87.5% | 0.0253 | |

A trial before it, with only two layers changed, had been a tie: 0.3044 against stock's 0.3030 at 3 bits.

The 4-bit file misses our own rule of at least 97% of stock's speed on two of the three cards tried. It was published as an exception,
and its model card says so.

## 9. Plain GGUF, dense: first try

Muse Glimmer 1.5 30B. Both files lost by a wide margin and were not released.

| File | Size | KLD | Same top word |
|---|---|---|---|
| WickTrim, 3-bit | 11.50 GB | 0.3450 | 78.0% |
| **llama.cpp IQ3_XXS** | 11.50 GB | **0.1054** | 87.5% |
| WickTrim, 4-bit | 15.26 GB | 0.1250 | 87.5% |
| **llama.cpp IQ4_XS** | 15.26 GB | **0.0218** | 94.3% |

A trial before it, with only two layers changed, had been a tie (0.1228 against 0.1229) and gave no warning.

We then squeezed six single layers for real. The price list had called the late layers cheapest, and they cost the most:

| Layer | Measured KLD | Estimated drift |
|---|---|---|
| 4 | 0.0032 | 0.897 |
| 13 | 0.0023 | 1.096 |
| 21 | 0.0084 | 0.237 |
| 30 | 0.0085 | 0.017 |
| 38 | 0.0125 | 0.026 |
| 47 | 0.0143 | 0.010 |

The ratio between the two columns varies 702 times. Why the estimate fails on this model is still open. New prices now have to pass
this check first. Qwen 4's never did: its plans came before the check, and its later sizes reused the same prices.

## 10. Plain GGUF, awkward shapes

Nemotron-Labs Cascade 3 30B-A3B. Its experts don't fit any llama.cpp type between 2.25 and 4.25 bits.

| File | Size | KLD | KLD, own answers | |
|---|---|---|---|---|
| WickTrim | 17.98 GB | 0.074 | 0.016 | tie |
| llama.cpp, MXFP4 experts | 17.98 GB | 0.074 | 0.017 | |
| WickTrim | 11.97 GB | 1.071 | 0.307 | broken, file removed |
| llama.cpp, Q2_0 experts | 10.64 GB | 1.565 | 0.802 | |

The small file could not finish "The capital of France is". It was public for a short time before we caught that. Every run now asks. Study 17 is the second try.

## 11. Learned rounding

The same file with better codes inside: the same type for every tensor, the same bytes and speed.

Qwen 4 35B-A3B Uncensored, 25.82 GB:

| File | KLD, wikitext-2 | KLD, source code |
|---|---|---|
| **WickTrim with learned rounding** | **0.1624 ± 0.0020** | 0.1838 ± 0.0035 |
| WickTrim | 0.1797 ± 0.0021 | 0.1923 ± 0.0037 |
| llama.cpp IQ3_XXS | 0.2675 ± 0.0027 | 0.2422 ± 0.0041 |

The gain on code is about the size of the error, so read it as "not worse". A first check on Qwen3 0.6B, four layers squeezed and
the rest at 8 bits: IQ3_XXS 0.071 to 0.041, IQ2_XXS 0.273 to 0.138, Q2_0 2.199 to 0.157, MXFP4
0.0375 to 0.0207.

The rounding can also learn its text too well. On one matrix, the error on text it had read fell to 0.25 of what it was, and to
only 0.42 on new text. Stronger damping (0.3 in place of 0.01) brought new text to 0.37, so that is the default.

## 12. Tuning with forward passes

Tuning a finished file's norms and scales without gradients. On llama.cpp's IQ2_XXS of Qwen3.5 4B it helped a little (0.5585 to
0.5346). On our Qwen 4 files it did not: at 3 bits no round helped; at 4 bits the tuned file tied the untuned one
(0.0662 against 0.0661). Nothing was released from it. It did help a Glimmer file later ([study 41](#41-forward-tune-on-the-remade-glimmer-file)).

## 13. Plain GGUF, dense: corrected prices

Muse Glimmer 1.5 30B again, 11.50 GB, with the price list put on the scale of the six measured layers of study 9.

| File | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|
| **WickTrim, corrected, learned rounding** | **0.0683 ± 0.0012** | 90.4% | 0.0566 ± 0.0014 |
| WickTrim, corrected | 0.0802 ± 0.0012 | 89.2% | **0.0556 ± 0.0013** |
| llama.cpp IQ3_XXS | 0.1053 ± 0.0015 | 87.6% | 0.0816 ± 0.0018 |

The six layers were measured on the same wikitext test, so the code column is the cleaner check of the plan. This program measures its
layers on a separate part of wikitext-2. Study 21 tries larger sizes.
This was our released 3-bit file until [study 41](#41-forward-tune-on-the-remade-glimmer-file) replaced it.

## 14. The program, start to finish

Qwen3 0.6B from the app in this repository: a quick run on a 4-core processor, 54 minutes, 0.35 GB. This is the first test against
llama.cpp's own planner (`llama-quantize --target-size`).

| File | KLD | Same top word | "The capital of France is" |
|---|---|---|---|
| WickTrim | **0.3572 ± 0.0089** | 70.3% | France |
| llama.cpp planner | 0.4630 ± 0.0089 | 65.6% | **Paris** |
| llama.cpp IQ3_XXS | 0.7697 ± 0.0132 | 57.6% | the capital of France |

The closest file of the three, and marked broken, because the full model says Paris. On this model too the price list was wrong
about a layer (a spread of 22.9 times over six layers), and the program corrected it. Learned rounding took the KLD from 0.699 to
0.413 on the validation text.

## 15. Mixed types on a cut model

Our own 60% expert cut of Qwen3.8-Flash-Next, against its 8-bit file.

| File | Size | KLD | Same top word |
|---|---|---|---|
| llama.cpp IQ2_XXS | 50.30 GB | 2.437 | 43.1% |
| llama.cpp IQ2_M | 53.56 GB | 1.336 | 57.2% |
| Mixed types, chosen by hand | 51.93 GB | 1.016 | 63.4% |
| The same with GPTQ rounding on one part | 51.93 GB | **0.590** | 72.5% |

A few small, sensitive parts at higher types beat a larger stock file. A picker that simply added up each part's error did much worse (3.56
against 1.01 for the mix chosen by hand): errors in some parts do not add up.

## 16. The n-gram table

Qwen 4 stores a table of word patterns that holds 36% of its weights. WickTrim leaves it as it is in the llama.cpp file. We measured two ways to
shrink it, against the same file with its table untouched.

| Table | Saved | KLD on wikitext | KLD on lessons |
|---|---|---|---|
| Q3_0 | 2.6 GB | 0.030 | 0.036 |
| Q2_KV, a type only our engine has | 5.1 GB | 0.054 | 0.064 |
| Q2_0 | 5.8 GB | 0.108 | 0.129 |
| Only the rows seen in our own chats | up to 89% of the rows | 0.553 | 0.737 |
| No table | all of it | 1.687 | 1.803 |

Dropping rows that are rarely read costs far too much. Fewer bits is a real trade. Study 23 tries fewer bits for some rows only.

## 17. Cascade 3 at 14 GB

The second try at the model of study 10, meant for 16 GB cards. Every expert tensor was rounded at Q2_0 first, then each of the 23
expert layers was squeezed alone to measure its real price. The plan gave 23 expert tensors Q2_0 and 23 MXFP4, and both kinds were rounded again.

llama.cpp has no file of this size, so the yardstick is our own: the better of two plain mixes made from standard types.

| File | Size | KLD, wikitext-2 | Same top word | KLD, source code | Short questions right | Long replies that looped |
|---|---|---|---|---|---|---|
| **WickTrim, plan and learned rounding** | 14.31 GB | **0.1246 ± 0.0014** | **84.7%** | **0.0542 ± 0.0014** | 9 of 10 | 0 of 4 |
| Better plain mix | 14.31 GB | 0.5716 ± 0.0044 | 69.1% | 0.2464 ± 0.0032 | 9 of 10 | 1 of 4 |
| Other plain mix | 14.31 GB | 0.7772 ± 0.0056 | 64.4% | 0.3225 ± 0.0040 | 8 of 10 | 3 of 4 |
| The same plan, ordinary rounding | 14.31 GB | 0.5965 ± 0.0041 | 68.2% | 0.2957 ± 0.0034 | 6 of 10 | 3 of 4 |
| All experts at Q2_0, learned rounding | 10.64 GB | 0.2724 ± 0.0027 | 78.2% | 0.1079 ± 0.0021 | 9 of 10 | 0 of 4 |
| llama.cpp, all experts at MXFP4 | 17.98 GB | 0.0750 ± 0.0009 | 88.3% | 0.0282 ± 0.0010 | 9 of 10 | 0 of 4 |

- **78% closer than the plain mix**, at the same speed: 210 against 209 tokens a second on one A100. The run cost about $6.
- **The larger llama.cpp file is still closer**, at 17.98 GB.
- **The rounding did the work.** With ordinary rounding the plan was slightly worse than the plain mix. We never rounded the plain mix, so what the
  plan adds here is unknown.
- **Not tested:** a real 16 GB card, and whether it does more jobs right.

## 18. Qwen 4 at four sizes

Qwen's own weights, not the Uncensored version of study 8. Each file has the bytes of the llama.cpp file beside it. The plan reused the prices
calculated on the Uncensored version, which we never checked by squeezing parts one at a time: the two models differ in 78 of the 340 planned tensors, by about 5% in the ones we sampled.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code | Writing speed |
|---|---|---|---|---|---|
| 25.82 GB | **WickTrim with learned rounding** | **0.1600 ± 0.0020** | **84.1%** | **0.1893 ± 0.0036** | 157 t/s, 100% |
| | plan alone | 0.1818 ± 0.0022 | 83.2% | 0.2058 ± 0.0038 | 161 t/s |
| | llama.cpp IQ3_XXS | 0.2658 ± 0.0027 | 79.3% | 0.2653 ± 0.0045 | 157 t/s |
| 30.85 GB | **WickTrim with learned rounding** | **0.0626 ± 0.0010** | **90.0%** | 0.0900 ± 0.0020 | 170 t/s, 96.6% |
| | plan alone | 0.0690 ± 0.0010 | 89.5% | **0.0894 ± 0.0020** | 170 t/s |
| | llama.cpp IQ4_XS | 0.0978 ± 0.0013 | 87.4% | 0.1084 ± 0.0023 | 176 t/s |
| 33.29 GB | **WickTrim with learned rounding** | **0.0489 ± 0.0008** | **91.2%** | **0.0624 ± 0.0014** | 173 t/s, 94.0% |
| | plan alone | 0.0530 ± 0.0008 | 90.7% | 0.0628 ± 0.0014 | 175 t/s |
| | llama.cpp Q4_K_M | 0.0822 ± 0.0011 | 88.3% | 0.0929 ± 0.0019 | 184 t/s |
| 36.81 GB | **WickTrim with learned rounding** | **0.0345 ± 0.0005** | **92.2%** | **0.0424 ± 0.0010** | 171 t/s, 95.0% |
| | plan alone | 0.0367 ± 0.0006 | **92.2%** | 0.0427 ± 0.0010 | 170 t/s |
| | llama.cpp Q5_K_M | 0.0442 ± 0.0006 | 91.4% | 0.0508 ± 0.0012 | 180 t/s |

- **40%, 36%, 41% and 22% closer** on wikitext, and 29%, 17%, 33% and 17% on code.
- **Three of the four write slower**, at 94% to 97% of llama.cpp's speed on one H200. If speed matters most at those sizes, use the llama.cpp file.
- **Rounding helped on wikitext at every size**, by 6% to 12%. On code it helped only at 3 bits.

## 19. Against ISTA DASLab's GSQ-RCO file

ISTA DASLab publish [Qwen 4 35B-A3B at IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), made with GSQ rounding and RCO's choice of
types. We scored it on the same texts, against the same full model. Every file has its full word table (the n-gram table): 21.8 GB at 8 bits in
theirs, 11.5 GB at 4 bits in ours. The full download is 37.3 GB for theirs, in two files, and 25.8 GB for ours, in one.

| File | Model part | KLD, wikitext-2 | Same top word | KLD, source code | Writing speed |
|---|---|---|---|---|---|
| **ISTA DASLab, GSQ-RCO** | 15.53 GB | **0.1158 ± 0.0016** | **86.8%** | **0.1279 ± 0.0027** | 168 t/s |
| Our plan at their size, ordinary rounding, their word tables | 15.53 GB | 0.1381 ± 0.0018 | 85.4% | 0.1577 ± 0.0031 | 170 t/s |
| Our released 3-bit file | 14.29 GB | 0.1600 ± 0.0020 | 84.1% | 0.1893 ± 0.0036 | 157 t/s |

At the same size theirs wins: our plan drifts 19% more on wikitext and 23% more on code. Theirs has learned rounding and ours did not in this test, so
it does not compare the two plans alone. Our plan with our rounding at that size is unproven in our lab, as we have yet to test.

## 20. Their file with our tables

The same file by ISTA DASLab, with the parts WickTrim doesn't plan (word tables and small matrices) taken from our file.

| File | Model part | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|---|
| ISTA DASLab, as published | 15.53 GB | **0.1158 ± 0.0016** | **86.8%** | **0.1279 ± 0.0027** |
| Their planned layers, everything else from our file | 14.36 GB | 0.1651 ± 0.0020 | 83.8% | 0.1849 ± 0.0036 |
| Our released 3-bit file | 14.29 GB | 0.1600 ± 0.0020 | 84.1% | 0.1893 ± 0.0036 |

Their lead is gone: ours is 3% lower on wikitext, and the gap on code is within the error. So the parts we leave alone account for much of it.
Study 22 finds out which.

## 21. Glimmer at three more sizes

Muse Glimmer 1.5 30B with the corrected prices of study 13, on one A100. Each file has the bytes of the llama.cpp file beside it.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code | Writing speed |
|---|---|---|---|---|---|
| 15.26 GB | **WickTrim with learned rounding** | **0.0138 ± 0.0003** | **95.5%** | **0.0132 ± 0.0004** | 55 t/s, 89% |
| | plan alone | 0.0174 ± 0.0003 | 95.0% | 0.0141 ± 0.0004 | 55 t/s |
| | llama.cpp IQ4_XS | 0.0219 ± 0.0003 | 94.2% | 0.0185 ± 0.0005 | 62 t/s |
| 16.94 GB | **WickTrim with learned rounding** | **0.0081 ± 0.0002** | **96.6%** | **0.0077 ± 0.0002** | 54 t/s |
| | plan alone | 0.0107 ± 0.0002 | 96.1% | 0.0083 ± 0.0002 | 54 t/s |
| | llama.cpp Q4_K_M | 0.0169 ± 0.0003 | 94.9% | 0.0145 ± 0.0004 | 52 t/s |
| 19.81 GB | **WickTrim with learned rounding** | **0.0033 ± 0.0001** | **97.9%** | **0.0031 ± 0.0001** | 48 t/s |
| | plan alone | 0.0042 ± 0.0001 | 97.4% | 0.0033 ± 0.0001 | 48 t/s |
| | llama.cpp Q5_K_M | 0.0052 ± 0.0001 | 97.1% | 0.0045 ± 0.0001 | 46 t/s |

- **37%, 52% and 37% closer** on wikitext, and 28%, 47% and 32% on code.
- **The IQ4_XS size failed our speed rule.** It writes at 89% of llama.cpp's speed and the rule asks for at least 97%, so it was not published.
- Public GSQ-RCO files of this model are in [study 29](#29-glimmer-beside-public-gsq-rco-files). On fresh text the two bigger files are also ahead of Xylolabs' regular files ([study 42](#42-every-maker-on-fresh-text)).

## 22. Which part makes the difference

Study 20 the other way round: our released 3-bit Qwen 4 file, with one group of parts at a time taken from ISTA DASLab's file. This ran on another card, so
the two starting files score slightly differently from study 19.

| Our 3-bit file with | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|
| nothing swapped | 0.1609 ± 0.0020 | 83.7% | 0.1890 ± 0.0036 |
| their n-gram table (8 bits) | 0.1592 ± 0.0020 | 83.8% | 0.1876 ± 0.0036 |
| their token table | 0.1589 ± 0.0020 | 83.8% | 0.1885 ± 0.0036 |
| **their joining matrices** | **0.1086 ± 0.0015** | **87.0%** | **0.1328 ± 0.0027** |
| all three | 0.1069 ± 0.0015 | 87.1% | 0.1303 ± 0.0027 |
| ISTA DASLab's own file | 0.1165 ± 0.0016 | 86.7% | 0.1284 ± 0.0027 |

- **The joining matrices are nearly the whole gap.** They are small tensors named `hc_*`. Our file keeps them at IQ3_XXS in 0.13 GB, as llama.cpp's
  recipe does. Theirs keeps them at Q8_0 in 0.36 GB.
- **The two word tables hardly matter**: each swap is within the error.
- **This is a mixed test file, not a release**, and part of it is their work, so it is not a win over their file. Study 24 has our own files with
  better matrices.

## 23. Fewer bits for rows read least

We counted which of the 160 million rows of Qwen 4's n-gram table are read in 78 million tokens of varied Latin-script text and code, then rounded the
rows read least to 2 bits and kept the others at 8. The rest of the file is our released 3-bit file.

| Rows at 2 bits | Table size | KLD, wikitext-2 | KLD, source code |
|---|---|---|---|
| none | 21.76 GB | 0.1592 ± 0.0020 | 0.1876 ± 0.0036 |
| the 34 million never read | 18.39 GB | 0.1606 ± 0.0020 | 0.1857 ± 0.0035 |
| the 86 million read least | 13.17 GB | 0.1651 ± 0.0021 | 0.1871 ± 0.0035 |
| all 160 million | 5.76 GB | 0.1773 ± 0.0023 | 0.2074 ± 0.0039 |

The plain 4-bit table of our released file takes 11.52 GB, less than either mix, and scores 0.1609. So the mix has no advantage yet. The sizes of the two mixes
are worked out, not from real files: a table with two types needs support that llama.cpp doesn't have.

## 24. Qwen 4 with better joining matrices

The four files of study 18, with the joining matrices kept at more bits, made from Qwen's own weights: `hc_*` at Q8_0, and `ple_key`, `ple_value`,
`ssm_beta_alpha` and `output_hc_*` at BF16. Those are the types in ISTA DASLab's file. The Q4_K_M size also has its word embeddings at Q8_0. The plan and the rounding are
those of study 18. The added bytes come on top, so we also gave llama.cpp's files the same matrices. One A100, single speed runs.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code | Writing speed |
|---|---|---|---|---|---|
| 26.09 GB | **WickTrim, new matrices** | **0.1097 ± 0.0015** | **86.9%** | **0.1342 ± 0.0027** | 97 t/s, 106% |
| 25.82 GB | WickTrim, study 18 | 0.1609 ± 0.0020 | 83.7% | 0.1890 ± 0.0036 | 91 t/s |
| 25.82 GB | llama.cpp IQ3_XXS | 0.2658 ± 0.0027 | 79.3% | 0.2653 ± 0.0045 | 92 t/s |
| 26.09 GB | llama.cpp IQ3_XXS, same matrices | 0.2354 ± 0.0026 | 80.8% | 0.2349 ± 0.0041 | 102 t/s |
| 31.07 GB | **WickTrim, new matrices** | **0.0475 ± 0.0008** | **91.3%** | **0.0584 ± 0.0014** | 100 t/s, 98% |
| 30.85 GB | WickTrim, study 18 | 0.0620 ± 0.0010 | 89.8% | 0.0908 ± 0.0020 | 97 t/s |
| 30.85 GB | llama.cpp IQ4_XS | 0.0978 ± 0.0013 | 87.4% | 0.1084 ± 0.0023 | 102 t/s |
| 31.07 GB | llama.cpp IQ4_XS, same matrices | 0.0871 ± 0.0012 | 87.9% | 0.0881 ± 0.0018 | 107 t/s |
| 33.74 GB | **WickTrim, new matrices and 8-bit embeddings** | **0.0362 ± 0.0006** | **92.1%** | **0.0436 ± 0.0010** | 110 t/s, 104% |
| 33.48 GB | WickTrim, new matrices only (not published) | 0.0374 ± 0.0006 | 92.1% | 0.0447 ± 0.0011 | 100 t/s |
| 33.29 GB | WickTrim, study 18 | 0.0483 ± 0.0007 | 91.2% | 0.0630 ± 0.0014 | 95 t/s |
| 33.29 GB | llama.cpp Q4_K_M | 0.0822 ± 0.0011 | 88.3% | 0.0929 ± 0.0019 | 106 t/s |
| 33.48 GB | llama.cpp Q4_K_M, same matrices | 0.0753 ± 0.0011 | 88.9% | 0.0778 ± 0.0017 | 113 t/s |
| 36.97 GB | **WickTrim, new matrices** | **0.0313 ± 0.0006** | **92.9%** | **0.0364 ± 0.0009** | 99 t/s, 96% |
| 36.81 GB | WickTrim, study 18 | 0.0350 ± 0.0005 | 92.4% | 0.0425 ± 0.0010 | 98 t/s |
| 36.81 GB | llama.cpp Q5_K_M | 0.0442 ± 0.0006 | 91.4% | 0.0508 ± 0.0012 | 103 t/s |
| 36.97 GB | llama.cpp Q5_K_M, same matrices | 0.0407 ± 0.0006 | 91.4% | 0.0456 ± 0.0011 | 110 t/s |

- **59%, 51%, 56% and 29% closer than llama.cpp's own files** on wikitext, and 49%, 46%, 53% and 28% on code, for 0.4% to 1.4% more bytes.
- **llama.cpp's files gain too**, by 8% to 11% on wikitext. Against those, at the same bytes, ours are 53%, 45%, 50% and 23% closer on wikitext, and 43%, 34%,
  43% and 20% on code. The Q4_K_M figures here are for our file without the 8-bit embeddings.
- **The gain is largest at 3 bits**, 32% over our file of study 18, and smallest at 5 bits, 10%.
- **At 3 bits we are about level with ISTA DASLab's file**: 0.110 against 0.116 on wikitext and 0.134 against 0.128 on code. Their file scored almost
  the same (0.117 and 0.128) on this type of card in study 22. The matrices' types come from their file.
- **Speeds are single runs**, up to 5% off either way. llama.cpp's files with the same matrices wrote faster than ours at every size. The 5-bit file missed our rule of 97%, and we published it with that noted.
- **Not made with the program in this repository.** It keeps these matrices at 8 bits too, but takes their bytes out of the plan, so its files stay at the
  llama.cpp file's size. That is unproven at full size in our lab, as we have yet to test.

## 25. The program, with the head and embeddings planned

The run of study 14 again, on the same model, text, llama.cpp and size, with one change: the output head and the word embeddings are priced and planned with
the layers. In study 14 they stayed at the types of the llama.cpp file. A quick run on a 4-core processor, 40 minutes, 0.35 GB.

| File | KLD | Same top word | "The capital of France is" |
|---|---|---|---|
| **WickTrim, head and embeddings planned** | **0.2179 ± 0.0054** | **75.1%** | **Paris** |
| WickTrim, study 14 | 0.3572 ± 0.0089 | 70.3% | France |
| llama.cpp planner | 0.4630 ± 0.0089 | 65.6% | **Paris** |
| llama.cpp IQ3_XXS | 0.7697 ± 0.0132 | 57.6% | the capital of France |

- **39% closer than study 14**, 53% closer than llama.cpp's planner and 72% closer than its IQ3_XXS file, at the same bytes. It wrote no slower than either.
- **The plan moved bits out of the head.** It went from Q5_K to IQ4_XS, which freed 24 MB for the layers. The embeddings stayed at IQ3_S.
- **Expect less on a large model.** On this one the head and embeddings are half of the file. On a 30B model they are a few percent. That is unproven in our
  lab, as we have yet to test.

## 26. Cascade 3 with rounding only

Nemotron-Labs Cascade 3 30B-A3B with every expert at one type, as in llama.cpp's own files, and only our learned rounding added. The types, bytes and speed are
the same in each pair. One A100.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code | Writing speed | |
|---|---|---|---|---|---|---|
| 17.98 GB | **MXFP4 experts, our rounding** | **0.0526 ± 0.0008** | **89.9%** | **0.0243 ± 0.0009** | 200 t/s, 100% | better |
| | llama.cpp, MXFP4 experts | 0.0747 ± 0.0009 | 88.3% | 0.0282 ± 0.0011 | 200 t/s | |
| 22.57 GB | Q5_0 experts, our rounding | 0.0315 ± 0.0006 | 92.5% | 0.0121 ± 0.0006 | 202 t/s, 100% | tie on wikitext, 9% closer on code |
| | llama.cpp, Q5_0 experts | 0.0320 ± 0.0006 | 92.5% | 0.0133 ± 0.0007 | 202 t/s | |

- **30% closer at 4 bits**, and 14% on code. In study 10 a plan of types without rounding tied at this size.
- **At 5 bits the gain is small**: 2% on wikitext, which is within the error, and 9% on code, about the size of the error. It costs no bytes and no speed.
- **For 0.9 GB more there is something better**: llama.cpp's own types with IQ4_NL experts ([study 28](#28-cascade-3-with-iq4_nl-experts)).
- All four files got 9 of 10 simple questions right and none got stuck in a loop.

## 27. Glimmer at IQ4_XS size with a faster plan

Study 21's plan at this size was closer but wrote at 89% of llama.cpp's speed. This time we timed four plans on the card and kept the fastest, which leaves 74% of the
tensors at IQ4_XS. Then came the rounding. One A100, 15.26 GB each.

| File | KLD, wikitext-2 | Same top word | KLD, source code | Writing speed |
|---|---|---|---|---|
| **WickTrim, faster plan and rounding** | **0.0153 ± 0.0003** | **95.5%** | **0.0161 ± 0.0005** | 67.5 t/s, 98.9% |
| the plan alone | 0.0210 ± 0.0004 | 94.6% | 0.0176 ± 0.0005 | 66.1 t/s |
| llama.cpp IQ4_XS | 0.0221 ± 0.0004 | 94.2% | 0.0189 ± 0.0005 | 68.2 t/s |

- **31% closer on wikitext and 15% on code**, and fast enough for our rule of 97%, so it is published.
- **Most of the gain is the rounding.** The plan alone is 5% closer.
- **The speed costs a little closeness**: the slow file of study 21 scored 0.0138, on another card and in another run.
- **On fresh text this lead does not hold on Wikipedia.** There Xylolabs' regular IQ4_XS file is closer than ours ([study 42](#42-every-maker-on-fresh-text)). This text had helped to set our prices.

## 28. Cascade 3 with IQ4_NL experts

Is our 17.98 GB file the best choice near its size? We scored it again beside other people's files and a stock choice we had not tried, experts at IQ4_NL. One A100.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|---|
| 17.94 GB | Xylolabs, IQ4_XS | 0.0814 ± 0.0009 | 87.9% | 0.0351 ± 0.0011 |
| 17.97 GB | mradermacher, i1 IQ4_XS | 0.1180 ± 0.0012 | 85.1% | 0.0540 ± 0.0015 |
| 17.98 GB | our published file, MXFP4 experts with our rounding | 0.0526 ± 0.0008 | 89.9% | 0.0243 ± 0.0009 |
| 18.90 GB | Xylolabs, IQ4_NL_M | 0.0404 ± 0.0006 | 91.3% | 0.0165 ± 0.0007 |
| 18.90 GB | llama.cpp, IQ4_NL experts | 0.0403 ± 0.0007 | 91.3% | 0.0163 ± 0.0008 |
| 18.90 GB | **IQ4_NL experts, our rounding** | **0.0366 ± 0.0006** | **91.8%** | **0.0147 ± 0.0006** |

- **If you have 0.9 GB to spare, a stock file with IQ4_NL experts beats our 17.98 GB one**: 23% closer on wikitext and 33% on code, without our rounding.
- **At its own size our file is the closest of the three we scored**, by 35% on wikitext and 31% on code over the next one.
- **Our rounding helps here too**: 9% on wikitext and 10% on code. On code that is about the size of the error.
- IQ4_NL wrote at 103% of the speed of MXFP4 on this card.
- The rounded file is on the [model page](https://huggingface.co/MouseWurX/Wicked-Cascade3-30B-A3B-GGUF). Asked our
  short questions after its release, it got 9 of 10 right and none of 4 long replies looped, the same as our 17.98 GB file.

## 29. Glimmer beside public GSQ-RCO files

Two groups publish files of this model made with GSQ rounding and RCO's choice of types: [ISTA DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), who made both methods, and
[Xylolabs](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF). We scored eight of their files beside two of ours in one run on one A100. Files are compared by the room they take on the graphics card,
because ISTA DASLab keep the word embeddings at BF16, and those can stay in system memory.

| On the card | Download | File | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|---|---|
| 8.30 GB | 10.99 GB | ISTA DASLab, IQ2_XS | 0.2052 ± 0.0028 | 83.3% | 0.1419 ± 0.0030 |
| 9.12 GB | 11.81 GB | ISTA DASLab, IQ2_S | 0.1577 ± 0.0024 | 85.8% | 0.1189 ± 0.0027 |
| 9.92 GB | 10.67 GB | Xylolabs, IQ2_XXS | 0.0890 ± 0.0013 | 88.9% | 0.0647 ± 0.0015 |
| 9.94 GB | 12.63 GB | ISTA DASLab, IQ3_XXS | 0.1164 ± 0.0019 | 87.8% | 0.0932 ± 0.0023 |
| 10.73 GB | 11.48 GB | Xylolabs, IQ2_XS | **0.0644 ± 0.0010** | 90.3% | **0.0505 ± 0.0012** |
| 10.74 GB | 11.50 GB | **WickTrim, IQ3_XXS size** | 0.0683 ± 0.0012 | **90.4%** | 0.0566 ± 0.0014 |
| 10.75 GB | 13.44 GB | ISTA DASLab, IQ3_S | 0.0741 ± 0.0013 | 89.9% | 0.0599 ± 0.0015 |
| 11.67 GB | 12.42 GB | Xylolabs, IQ3_XXS | 0.0443 ± 0.0008 | 92.1% | 0.0348 ± 0.0009 |
| 13.35 GB | 14.10 GB | Xylolabs, Q3_K_XL | 0.0223 ± 0.0004 | 94.3% | 0.0208 ± 0.0006 |
| 14.50 GB | 15.26 GB | **WickTrim, IQ4_XS size** | 0.0153 ± 0.0003 | 95.5% | 0.0161 ± 0.0005 |

- **Xylolabs' file of our size is closer than ours.** Ours drifts 6% more on wikitext and 12% more on code, both past the error.
- **Ours is closer than ISTA DASLab's with the same room on the card**: 8% less drift on wikitext and 6% less on code, in a download 1.9 GB smaller. The gap on code is
  only just past the error.
- **For 0.9 GB more, Xylolabs' next file is a better buy than ours at 3 bits**: 35% less drift.
- **At 4 bits there is no fair pair.** Our IQ4_XS size is the closest of the ten, and also the largest.
- The three files of the same size write at about the same speed.
- Both groups use GSQ and RCO, and at this size their files differ by 13% on wikitext. The name of a method does not settle the result.

## 30. Qwen 4 beside public GSQ-RCO files

The same question on Qwen 4: five files by [ISTA DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and two by [Xylolabs](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-GSQ-RCO-GGUF) beside three of ours, in one run on one A100. Every file used the same 8-bit
word table (21.8 GB), so only the model parts differ. That makes our scores slightly lower than in [study 24](#24-qwen-4-with-better-joining-matrices): with its own 4-bit table,
our 3-bit file scored 0.1097 and 0.1342 again. Not every size either maker publishes was scored.

| Model part | On the card | File | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|---|---|
| 14.46 GB | 12.96 GB | ISTA DASLab, Q3_K_XXS | 0.1963 ± 0.0026 | 82.8% | 0.2135 ± 0.0042 |
| 14.46 GB | 12.96 GB | ISTA DASLab, Q2_K_XL | 0.1543 ± 0.0020 | 84.5% | 0.1652 ± 0.0034 |
| 14.46 GB | 13.56 GB | Xylolabs, Q2_K_XL | 0.1395 ± 0.0019 | 85.4% | 0.1474 ± 0.0030 |
| 14.57 GB | 13.96 GB | **WickTrim, IQ3_XXS size** | 0.1073 ± 0.0015 | 86.9% | 0.1313 ± 0.0027 |
| 15.54 GB | 14.03 GB | ISTA DASLab, IQ3_XXS | 0.1165 ± 0.0016 | 86.7% | 0.1284 ± 0.0027 |
| 15.54 GB | 14.63 GB | Xylolabs, IQ3_XXS | **0.1054 ± 0.0015** | **87.3%** | **0.1166 ± 0.0025** |
| 18.77 GB | 17.27 GB | ISTA DASLab, Q3_K_XL | 0.0697 ± 0.0011 | 89.4% | 0.0828 ± 0.0019 |
| 19.55 GB | 18.94 GB | **WickTrim, IQ4_XS size** | 0.0458 ± 0.0007 | 91.6% | 0.0526 ± 0.0013 |
| 20.92 GB | 19.42 GB | ISTA DASLab, Q4_K_S | 0.0444 ± 0.0007 | 91.6% | 0.0507 ± 0.0012 |
| 22.22 GB | 21.36 GB | **WickTrim, Q4_K_M size** | 0.0339 ± 0.0006 | 92.5% | 0.0376 ± 0.0009 |

Bold scores are the lowest at 3 bits.

- **With the same size of model part, ours is closer**: at about 14.5 GB, 23% less drift than Xylolabs' file on wikitext and 11% less on code, and 30% and 21% less than ISTA
  DASLab's Q2_K_XL. Ours takes 0.4 and 1.0 GB more on the graphics card than they do, so part of that lead is paid for.
- **With the same room on the card, we are about level with ISTA DASLab's IQ3_XXS**: 8% less drift on wikitext, level on code.
- **Xylolabs' next size up beats ours on code.** It takes 0.7 GB more on the card and 1.0 GB more in the model part. Wikitext is level, but ours drifts 13% more on code. If it
  fits your card, it is the closer 3-bit file.
- **At 4 bits, about level too**: ISTA DASLab's Q4_K_S is 3% lower on wikitext and level on code. Our IQ4_XS size is 1.4 GB smaller in the model part and 0.5 GB on the card.
- Unsloth's files came later, in [study 45](#45-every-maker-on-qwen-4): on code the smaller ones beat ours.
- Ours wrote as fast as ISTA DASLab's IQ3_XXS and Q4_K_S (100% and 101%). Xylolabs' files were not timed.

## 31. Cascade 3 at in-between sizes

Three of our Cascade files hold the same experts, rounded at three types: Q2_0, MXFP4 and IQ4_NL. So a file of another size can be put together by taking each expert tensor from one of
them, with nothing rounded again. The planner chose which, from the layer-by-layer prices of the 14.31 GB file. We found no llama.cpp file at these sizes, so four public files of about
the same size stood beside them, in one run on one A100.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|---|
| 13.85 GB | [netprojects](https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) LayerFit Q2_0_M | 0.2535 ± 0.0025 | 78.7% | 0.0893 ± 0.0020 |
| 14.31 GB | ours, released | 0.1246 ± 0.0014 | 84.7% | 0.0542 ± 0.0014 |
| 15.19 GB | **mix**: 18 expert tensors at Q2_0, 24 at MXFP4, 4 at IQ4_NL | **0.1130 ± 0.0013** | 85.6% | **0.0477 ± 0.0012** |
| 16.00 GB | **mix**: 13, 28 and 5 | **0.0981 ± 0.0012** | 86.4% | **0.0423 ± 0.0012** |
| 16.00 GB | netprojects LayerFit Q2_0_L | 0.1579 ± 0.0018 | 83.3% | 0.0554 ± 0.0012 |
| 17.00 GB | **mix**: 7, 32 and 7 | **0.0778 ± 0.0009** | 87.9% | **0.0317 ± 0.0009** |
| 17.04 GB | [Xylolabs](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) Q3_M | 0.1045 ± 0.0011 | 86.2% | 0.0451 ± 0.0012 |
| 17.12 GB | [FiskQ](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) MXFP4 | 0.0993 ± 0.0014 | 86.5% | 0.0543 ± 0.0012 |

- **At 16 GB, 38% less drift** than netprojects' file on wikitext and 24% less on code.
- **At 17 GB, 26% less** than Xylolabs' file on wikitext and 30% less on code, and 22% and 42% less than FiskQ's.
- **At 15.2 GB** we found no public file to compare with. It drifts 9% less than our 14.31 GB file on wikitext and 12% less on code, for 0.9 GB more.
- **The last gigabyte matters most.** Even llama.cpp's own 17.98 GB file (0.0747) is about level with our 17 GB mix on wikitext (0.0778), and slightly closer. So the three are for people who can't fit an 18 GB file.
- Each mix got 9 of 10 short questions right, and none of its 4 long replies looped. They write as fast as our 17.98 GB file.
- **All three are released** on the [model page](https://huggingface.co/MouseWurX/Wicked-Cascade3-30B-A3B-GGUF). Their plans can be
  [looked up](reproduce.md#1-the-published-plans), and the script, plans and raw scores are in [`runs/cascade-sizes`](../runs/cascade-sizes).

## 32. The same mix at 18 GB

In the same run, a fourth mix had the bytes of our 17.98 GB file, which keeps every expert at MXFP4: 3 expert tensors at Q2_0, 19 at MXFP4 and 24 at IQ4_NL.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|---|
| 17.98 GB | **ours, every expert at MXFP4** | **0.0526 ± 0.0008** | 89.9% | 0.0243 ± 0.0009 |
| 17.98 GB | the mix | 0.0556 ± 0.0008 | 89.8% | 0.0233 ± 0.0008 |

**No gain, not released.** The mix drifts 6% more on wikitext and is level on code. The planner had expected 0.0447. All four mixes drifted 18% to 32% more than their prices said.

## 33. NemoChonk at 2 bits

[NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is the largest model we have tried. Mistral ship its experts in MXFP4, already at about 4 bits, so the full model here is the
[53 GB GGUF](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) that keeps them as shipped. 16 pieces of 2,048 tokens a text.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code |
|---|---|---|---|---|
| 29.83 GB | **WickTrim, IQ2_XXS size** | **0.0944 ± 0.0018** | **88.1%** | **0.1063 ± 0.0032** |
| 28.21 GB | [Xylolabs](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF), GSQ-RCO IQ2_XXS | 0.1073 | 87.2% | 0.3100 |
| 26.76 GB | [Unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF), UD-IQ2_XXS | 0.2418 | 81.0% | 0.1879 |
| 29.83 GB | our plan, llama.cpp's rounding | 0.4651 ± 0.0062 | 73.5% | 0.3396 ± 0.0076 |
| 28.72 GB | plain IQ2_XXS mix, made by us | 0.5854 ± 0.0074 | 70.5% | 0.3936 ± 0.0084 |

- **On code, a clear lead**: 66% less drift than Xylolabs' file and 43% less than Unsloth's.
- **On wikitext, about level with Xylolabs'.** Ours reads 12% lower, but its plan was corrected with eight layers scored on these same two texts. Study 34 has the same files on fresh text.
- **Ours is the biggest of the three**, by 1.6 GB over Xylolabs' and 3.1 GB over Unsloth's. The experts take the same 24.36 GB in ours as in Xylolabs'. The rest is in the smaller parts,
  which we keep at 8 bits. We have not tested what the same space would do for theirs.
- **The prices ranked the layers wrongly again**, by up to 171 times, and this time we knew before planning. The corrected prices went into the first plan.
- **Most of the gain is the rounding.** The plan alone took 21% off the plain mix's drift on wikitext and 14% on code. The rounding then took off 80% and 69%.
- It writes as fast as the plain mix (99.8%). It got 10 of 10 short questions right, and none of its 4 long replies looped; the plain mix looped in one.
- The plan can be [looked up](reproduce.md#1-the-published-plans). Scripts and scores: [`runs/nemochonk-2bit`](../runs/nemochonk-2bit).

## 34. Two files on fresh text

Glimmer's plan had used scores on the wikitext test, and NemoChonk's on both tests. So we scored both files again on three texts that no price, plan or rounding of ours has read: Wikipedia articles as of April
2026, C and C++ code (zstd, libuv, LevelDB), and other code (Flask, ripgrep and Vue, in Python, Rust and TypeScript). 32 pieces of 2,048 tokens each. These texts are harder than the older ones, so compare only within a table.

| Glimmer 1.5 30B | Download | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|---|
| Xylolabs, IQ2_XS | 11.48 GB | **0.0850 ± 0.0013** | **0.0928 ± 0.0019** | **0.1006 ± 0.0018** |
| **WickTrim, IQ3_XXS size** | 11.50 GB | 0.1006 ± 0.0016 | 0.1015 ± 0.0021 | 0.1171 ± 0.0022 |
| Xylolabs, IQ3_XXS | 12.42 GB | 0.0562 ± 0.0009 | 0.0656 ± 0.0015 | 0.0670 ± 0.0013 |
| ISTA DASLab, IQ3_XXS | 12.63 GB | 0.1687 ± 0.0027 | 0.1633 ± 0.0032 | 0.1887 ± 0.0032 |
| ISTA DASLab, IQ3_S | 13.44 GB | 0.1067 ± 0.0018 | 0.1106 ± 0.0024 | 0.1277 ± 0.0024 |
| Xylolabs, Q3_K_XL | 14.10 GB | 0.0308 ± 0.0006 | 0.0351 ± 0.0010 | 0.0384 ± 0.0008 |

| NemoChonk Nano 95B-A7B | Download | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|---|
| Unsloth, UD-IQ2_XXS | 26.76 GB | 0.2629 ± 0.0032 | 0.3355 ± 0.0049 | 0.2456 ± 0.0038 |
| Xylolabs, IQ2_XXS | 28.21 GB | 0.1331 ± 0.0019 | 0.8383 ± 0.0081 | 0.5261 ± 0.0061 |
| **WickTrim, IQ2_XXS size** | 29.83 GB | **0.1143 ± 0.0015** | **0.1997 ± 0.0033** | **0.1596 ± 0.0028** |
| Xylolabs, IQ3_XXS | 41.38 GB | 0.0372 ± 0.0006 | 0.0793 ± 0.0016 | 0.0604 ± 0.0012 |
| Unsloth, UD-IQ3_XXS | 41.40 GB | 0.0509 ± 0.0009 | 0.0887 ± 0.0017 | 0.0615 ± 0.0014 |

- **NemoChonk is ahead of both 2-bit rivals on all three texts**: 14%, 76% and 70% less drift than Xylolabs' file, which is 1.6 GB smaller, and 57%, 40% and 35% less than Unsloth's, 3.1 GB smaller.
- **On Glimmer, Xylolabs' file is better at our size.** Ours drifts 18%, 9% and 16% more. Study 29 said 6% and 12%.
- **Against ISTA DASLab's Glimmer file with the same room on the card (IQ3_S), ours is still ahead**: 6%, 8% and 8% less drift, all past the error.
- **The old wikitext test flattered our Glimmer file.** A plan checked on its own test would do that, though the new text may also differ in other ways. We take the fresh scores as the result.
- Our other files of these two models, and every other maker's, got their scores on these texts later, in [study 42](#42-every-maker-on-fresh-text).
- Script, sources of the texts and raw scores: [`runs/fresh-text`](../runs/fresh-text).

## 35. Four more sizes of Qwen 4

Four sizes between llama.cpp's 2-bit and 4-bit files, with the method and the joining matrices of [study 24](#24-qwen-4-with-better-joining-matrices). The planned matrices get the bytes that ISTA DASLab's files of
these sizes give them. Many of them are the same as in our 3- and 4-bit files, so those were copied and not rounded again: [the planner](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/qwen4-in-between/plan.py) added a small cost to each matrix it would have to round anew.
That put the priced drift 0.3% to 1.1% above planning each size freely. The llama.cpp files have the same joining matrices too. One H200.

| Size | File | KLD, wikitext-2 | Same top word | KLD, source code | Writing speed |
|---|---|---|---|---|---|
| 24.08 GB | **WickTrim, IQ2_M size** | **0.1833 ± 0.0023** | **83.3%** | **0.2051 ± 0.0039** | 100% |
| 24.11 GB | llama.cpp IQ2_M, same matrices | 0.3745 ± 0.0035 | 75.3% | 0.3247 ± 0.0052 | |
| 25.09 GB | **WickTrim, Q2_K size** | **0.1402 ± 0.0019** | **85.6%** | **0.1743 ± 0.0035** | 95% |
| 25.41 GB | llama.cpp Q2_K, same matrices | 0.3649 ± 0.0037 | 76.4% | 0.3333 ± 0.0057 | |
| 27.24 GB | **WickTrim, IQ3_S size** | **0.0860 ± 0.0012** | **88.3%** | **0.1081 ± 0.0023** | 99% |
| 27.64 GB | llama.cpp IQ3_S, same matrices | 0.1688 ± 0.0019 | 83.3% | 0.1664 ± 0.0031 | |
| 29.40 GB | **WickTrim, Q3_K_M size** | **0.0583 ± 0.0008** | **90.4%** | **0.0719 ± 0.0016** | 92% |
| 29.16 GB | llama.cpp Q3_K_M, same matrices | 0.1484 ± 0.0018 | 84.6% | 0.1506 ± 0.0029 | |

And beside GSQ-RCO files, each with the same 8-bit word table. A star marks a score from the run of study 30, on another card:

| On the card | File | KLD, wikitext-2 | KLD, source code |
|---|---|---|---|
| 11.89 GB | ISTA DASLab, IQ2_S | 0.2056 | 0.2102 |
| 11.95 GB | **WickTrim, IQ2_M size** | 0.1812 | 0.2015 |
| 12.48 GB | Xylolabs, IQ2_S | **0.1785** | **0.1839** |
| 12.96 GB | ISTA DASLab, Q2_K_XL * | 0.1543 | 0.1652 |
| 12.96 GB | **WickTrim, Q2_K size** | **0.1394** | 0.1689 |
| 13.56 GB | Xylolabs, Q2_K_XL * | 0.1395 | **0.1474** |
| 15.11 GB | ISTA DASLab, IQ3_S | 0.0935 | 0.1066 |
| 15.11 GB | **WickTrim, IQ3_S size** | 0.0849 | 0.1055 |
| 15.71 GB | Xylolabs, IQ3_S | **0.0848** | **0.0939** |
| 17.27 GB | ISTA DASLab, Q3_K_XL * | 0.0697 | 0.0828 |
| 17.27 GB | **WickTrim, Q3_K_M size** | **0.0571** | **0.0677** |

- **49% to 62% closer than llama.cpp's files on wikitext**, and 35% to 52% on code. The first three are smaller than the llama.cpp file beside them, the last is 0.8% bigger.
- **With the same room on the card as ISTA DASLab's files, ours are closer on wikitext** by 9% to 18%. On code the largest is 18% closer and the other three are about level (4% closer to 2% further).
- **Xylolabs' files are closer on code**: ours drift 10% to 15% more. Theirs take 0.5 to 0.6 GB more on the card. Wikitext is level. We have not scored their Q3_K_XL.
- **Two write slower**, at 95% and 92% of llama.cpp's speed. That was under the 97% we asked for at the time, and they were published with it noted.
- **At 24 GB the plan alone scored 0.2180 and 0.2267.** The rounding took off 16% on wikitext and 10% on code.
- They got 10 of 10 short questions right, and none of their 4 long replies looped. Our 3-bit file, scored again as a check, came back at 0.1098 and 0.1340 (0.1097 and 0.1342 before).
- Scripts, type lists and scores: [`runs/qwen4-in-between`](../runs/qwen4-in-between).

## 36. The program with the stop check

The run of study 25 once more, with two changes. The program now reads and tests on source code as well as wikitext-2, and before the rounding it checks that its
plan would win. The file to beat was the one from llama.cpp's own planner. Qwen3 0.6B, a quick run on a 4-core processor, 67 minutes, 0.35 GB.

| File | KLD, wikitext-2 | Same top word | KLD, source code | Writing speed, three timings |
|---|---|---|---|---|
| **WickTrim** | **0.2699 ± 0.0057** | **71.4%** | **0.1955 ± 0.0052** | 31, 33 and 34 tokens a second |
| llama.cpp planner | 0.4690 ± 0.0091 | 64.9% | 0.3605 ± 0.0088 | 36, 41 and 42 |
| llama.cpp IQ3_XXS | 0.8013 ± 0.0134 | 56.2% | 0.6287 ± 0.0142 | 29, 31 and 37 |

- **42% closer than llama.cpp's planner on wikitext and 46% on code.** Our file gets the capital of France right, the planner's file does not.
- **The verdict is "slower".** It writes at 80% to 84% of the speed of the planner's file on this processor, under the 90% we ask for. It is about as fast as the IQ3_XXS file.
- **The check took 27 of the 67 minutes.** It found five groups of weights priced wrongly and planned again. The new plan measured 2.5% worse, so it kept the first one. At the same
  bytes, both with ordinary rounding, that plan was 7% closer than the planner's on wikitext and 10% on code. On three layers the rounding took off another 26% and 24%.
- **Its forecast was too careful.** It expected 0.379 and 0.297 for the finished file.
- **On wikitext alone, study 25 did better** (0.218), where the program read nothing but wikitext. This plan has to serve code too. We did not score study 25's file on code.

## 37. NemoChonk with smaller types outside the experts

Our 29.83 GB file of [study 33](#33-nemochonk-at-2-bits) keeps everything outside its experts at Q8_0, 5.4 GB in all. First we measured what those parts cost at lower types, one part at a time, with the experts as
Mistral ships them. KLD on wikitext-2, against the same model with all of these parts at Mistral's full size (at Q8_0 all together cost 0.0016):

| Part | Now | at Q5_K | at IQ4_XS | at IQ3_XXS |
|---|---|---|---|---|
| Mixing attention | 2.09 GB | 0.0029 | 0.0079 | 0.0272 |
| Output | 0.86 GB | 0.0011 | 0.0050 | 0.0276 |
| Embeddings | 0.86 GB | 0.0011 | 0.0012 | **0.0019** |
| Shared experts | 0.75 GB | 0.0027 | 0.0071 | 0.0281 |
| Dense layers | 0.32 GB | 0.0015 | 0.0034 | |
| Plain attention | 0.23 GB | 0.0023 | 0.0059 | |
| Joining matrices | 0.14 GB | 0.0030 | 0.0084 | |
| Small attention parts | 0.03 GB | 0.0010 | 0.0011 | |

Then we made three mixes with the same experts and scored them on the fresh texts of [study 34](#34-two-files-on-fresh-text), 32 pieces of 2,048 tokens each:

| Download | File | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|---|
| 26.76 GB | Unsloth, UD-IQ2_XXS | 0.2629 ± 0.0032 | 0.3355 ± 0.0049 | 0.2456 ± 0.0038 |
| 27.32 GB | **WickTrim, released** | **0.1280 ± 0.0016** | **0.2145 ± 0.0035** | **0.1711 ± 0.0029** |
| 27.56 GB | mix 2 | 0.1213 ± 0.0016 | 0.2083 ± 0.0034 | 0.1648 ± 0.0028 |
| 27.86 GB | mix 1 | 0.1175 ± 0.0015 | 0.2035 ± 0.0033 | 0.1644 ± 0.0028 |
| 28.21 GB | Xylolabs, IQ2_XXS | 0.1331 ± 0.0019 | 0.8383 ± 0.0081 | 0.5261 ± 0.0061 |
| 29.83 GB | WickTrim, everything else at Q8_0 | 0.1143 ± 0.0015 | 0.1997 ± 0.0033 | 0.1596 ± 0.0028 |

- **Smaller than Xylolabs' file by 0.9 GB and closer on all three texts**, by 4%, 74% and 67%. It is 0.6 GB bigger than Unsloth's and 51%, 36% and 30% closer.
- **It was picked on these texts**: the smallest of the three mixes that beat Xylolabs' file by 2% on each. So the 4% on Wikipedia may be partly luck.
- **2.5 GB saved for 12%, 7% and 7% more drift** than our 29.83 GB file. It also writes 18% faster, 105 against 89 tokens a second on one A100.
- **The embeddings can go to 3 bits for almost nothing. The output can't**: at IQ3_XXS it costs 15 times as much.
- It got 10 of 10 short questions right, but 1 of its 4 long replies got stuck repeating itself. The 29.83 GB file had none.
- Time ran out before the last six of 28 part tests, the routers among them. These parts have llama.cpp's ordinary rounding. Ours on them is unproven in our lab, as we have yet to test.
- Scripts and scores: [`runs/nemochonk-sizes`](../runs/nemochonk-sizes) ([`nemorest.sh`](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/nemochonk-sizes/nemorest.sh), `parts.json`, `result.json`).

## 38. Three bigger sizes of NemoChonk

Every expert was rounded once at IQ3_XXS. With the rounded 2-bit experts of study 33 and the experts as Mistral ships them (MXFP4), that makes three pools, and a plan picks from them for each size. Everything else stays at Q8_0.
The same fresh texts; the 29.83 GB file scored the same as in study 34, so both runs are one test.

| Download | File | KLD, Wikipedia | KLD, C code | KLD, other code | Writing speed |
|---|---|---|---|---|---|
| 33.99 GB | **WickTrim, IQ2_M size** | **0.0709 ± 0.0010** | **0.1438 ± 0.0026** | **0.1084 ± 0.0020** | 86 tokens a second |
| 39.99 GB | **WickTrim, IQ3_XXS size** | **0.0322 ± 0.0005** | **0.0760 ± 0.0016** | **0.0573 ± 0.0013** | 84 |
| 41.38 GB | Xylolabs, IQ3_XXS | 0.0372 ± 0.0006 | 0.0793 ± 0.0016 | 0.0604 ± 0.0012 | |
| 41.40 GB | Unsloth, UD-IQ3_XXS | 0.0509 ± 0.0009 | 0.0887 ± 0.0017 | 0.0615 ± 0.0014 | |
| 45.92 GB | **WickTrim, IQ3_M size** | **0.0187 ± 0.0003** | **0.0478 ± 0.0011** | **0.0347 ± 0.0008** | 90 |

- **At 3 bits, 1.4 GB smaller than Xylolabs' file and 13%, 4% and 5% closer.** The two leads on code are only just past both margins of error together. Against Unsloth's file it is 37%, 14% and 7%.
- **The 40 GB file has no plan.** Every expert is at IQ3_XXS. A planned mix of 41.37 GB came out about level with it on our usual texts (0.0313 and 0.0391, against 0.0287 and 0.0395), so we kept the smaller file.
  llama.cpp's rounding with the same types scored 0.0895 and 0.0830 there, so the rounding took off 68% and 52%.
- **We scored no other maker's file near 34 or 46 GB here.** [Study 42](#42-every-maker-on-fresh-text) does: rivals' 50 GB files are far closer than our biggest.
- **Each got 10 of 10 short questions right.** The 34 GB file got stuck repeating itself in 1 of 4 long replies, the other two in none.
- **Speeds** are the middle of three rounds in turns on one A100, against each other. We timed no plain file and no rival there.
- The prices were off by up to 78 times between layers, against a limit of 8, and were corrected with eight layers before any plan, as in study 33. Those layers were scored on our two usual texts, so go by the fresh scores.
- The 34 and 46 GB plans can be [looked up](reproduce.md#1-the-published-plans). Scripts, plans and scores: [`runs/nemochonk-sizes`](../runs/nemochonk-sizes).

## 39. What Glimmer's parts really cost

Xylolabs' file beat ours at the same size (studies [29](#29-glimmer-beside-public-gsq-rco-files) and [34](#34-two-files-on-fresh-text)), and its header shows more bytes for feed-forward and fewer for attention, a mix
that our prices called worse. Our check in study 9 had only ever measured whole layers. So we squeezed twelve groups of matrices to IQ2_XXS one at a time, starting from Xylolabs' types, and compared what each really
cost with what our prices said. Everything here has llama.cpp's ordinary rounding. One A100, $3.53.

| Group | Our prices said | KLD added, wikitext-2 | KLD added, source code |
|---|---|---|---|
| Attention, front third | 0.0255 | 0.0113 (0.44 times) | 0.0051 (0.20) |
| Attention, middle third | 0.0624 | 0.0697 (1.12) | 0.0472 (0.76) |
| Attention, back third | 0.0345 | 0.0572 (1.66) | 0.0431 (1.25) |
| Feed-forward, front third | 0.0132 | 0.0129 (0.98) | 0.0047 (0.36) |
| Feed-forward, middle third | 0.0624 | 0.1012 (1.62) | 0.0711 (1.14) |
| Feed-forward, back third | 0.1478 | 0.1468 (0.99) | 0.1015 (0.69) |

Six more groups, by kind of matrix, are in the script's scores. With all twelve in the prices, we planned again at the bytes of our file:

| 11.50 GB, ordinary rounding | KLD, wikitext-2 | KLD, source code |
|---|---|---|
| our first plan (study 13) | 0.0802 ± 0.0012 | 0.0556 ± 0.0013 |
| Xylolabs' types (11.48 GB) | 0.0752 ± 0.0011 | 0.0529 ± 0.0012 |
| **new plan** | **0.0689 ± 0.0010** | **0.0465 ± 0.0011** |

- **The prices were wrong inside the layers too.** The new plan drifts 14% less than our first on wikitext and 16% less on code, before any learned rounding.
- **These two texts helped to price the new plan**, so they flatter it. Study 40 has fresh ones.
- Two other ways to use the measurements, one more careful and one for code only, came out within 2% on wikitext and 6% on code.
- Scripts and scores: [`runs/glimmer-tuned`](../runs/glimmer-tuned) ([`glimsplit.sh`](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-tuned/glimsplit.sh)), [`glimmer-split`](../runs/scores/glimmer-split-wiki.tsv).

## 40. Glimmer planned again at three sizes

The new prices at 11.50 GB, and at the sizes of Xylolabs' next two files. All matrices were rounded with our learned rounding, on a text that was now one third C and C++. One A100, $11.19. First on our usual texts, which helped with the plan:

| Size | File | KLD, wikitext-2 | KLD, source code | Writing speed |
|---|---|---|---|---|
| 11.50 GB | **WickTrim** | 0.0710 ± 0.0012 | **0.0355 ± 0.0010** | 106% |
| | the same plan, ordinary rounding | **0.0689 ± 0.0010** | 0.0465 ± 0.0011 | |
| | llama.cpp IQ3_XXS | 0.1073 ± 0.0015 | 0.0820 ± 0.0018 | |
| 12.42 GB | **WickTrim** | **0.0477 ± 0.0009** | **0.0248 ± 0.0007** | 115% |
| | the same plan, ordinary rounding | 0.0485 ± 0.0009 | 0.0327 ± 0.0009 | |
| 12.70 GB | llama.cpp IQ3_S | 0.0661 ± 0.0009 | 0.0507 ± 0.0012 | |
| 14.10 GB | **WickTrim** | **0.0230 ± 0.0005** | **0.0134 ± 0.0004** | 98% |
| | the same plan, ordinary rounding | 0.0250 ± 0.0004 | 0.0170 ± 0.0004 | |
| 13.86 GB | llama.cpp Q3_K_M | 0.0632 ± 0.0009 | 0.0520 ± 0.0013 | |

Then on the fresh texts of [study 34](#34-two-files-on-fresh-text), which neither the plan nor the rounding read. Our first file scored the same as it did there, so both runs are one test:

| Download | File | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|---|
| 11.48 GB | Xylolabs, IQ2_XS | **0.0850 ± 0.0013** | 0.0928 ± 0.0019 | 0.1006 ± 0.0018 |
| 11.50 GB | **WickTrim, new plan** | 0.1090 ± 0.0018 | **0.0735 ± 0.0017** | **0.0943 ± 0.0018** |
| 11.50 GB | WickTrim, first file | 0.1006 ± 0.0016 | 0.1015 ± 0.0021 | 0.1171 ± 0.0022 |
| 12.42 GB | Xylolabs, IQ3_XXS | **0.0562 ± 0.0009** | 0.0656 ± 0.0015 | 0.0670 ± 0.0013 |
| 12.42 GB | **WickTrim** | 0.0747 ± 0.0014 | **0.0515 ± 0.0013** | **0.0662 ± 0.0014** |
| 14.10 GB | Xylolabs, Q3_K_XL | **0.0308 ± 0.0006** | 0.0351 ± 0.0010 | 0.0384 ± 0.0008 |
| 14.10 GB | **WickTrim** | 0.0344 ± 0.0007 | **0.0263 ± 0.0008** | **0.0321 ± 0.0007** |

- **Better than Xylolabs' files on C code, by 21% to 25%, and worse on Wikipedia, by 28%, 33% and 11%.** On other code ours drift 6%, 1% and 17% less; the 1% is within the error.
- **The rounding helped code and not Wikipedia.** At 11.50 GB it took 24% off the drift on code and added 3% on wikitext. We suspected the new rounding text. [Study 43](#43-where-glimmers-wikipedia-loss-comes-from) shows that it is the rounding and not the plan, and [study 44](#44-glimmer-rounded-again-with-more-varied-text) that another text alone does not fix it.
- All three got 10 of 10 short questions right, and none of their 4 long replies looped.
- New plans for the Q4_K_M and Q5_K_M sizes, with ordinary rounding, came out 3% closer to 11% further than the ones we published, so those files stay.
- The 11.50 GB file went on to study 41. The 14.10 GB one was released later, with [study 46](#46-new-plans-and-a-bigger-importance-matrix-for-glimmer). The 12.42 GB one is not released.
- Scripts, plans and scores: [`runs/glimmer-tuned`](../runs/glimmer-tuned) ([`glimre.sh`](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-tuned/glimre.sh), `fresh.json`), [`glimmer-remade`](../runs/scores/glimmer-remade-wiki.tsv).

## 41. Forward tune on the remade Glimmer file

[`forward_tune.py`](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/src/wicktrim/scripts/forward_tune.py) is the step of [study 12](#12-tuning-with-forward-passes): it compares how loud each channel is in the full model and in the finished file, and turns the file's channels up or
down to match. No training, and the same types, bytes and speed. It worked from text of its own, half wikitext-2 and half code in 14 languages, and kept two of three rounds. We had decided beforehand to keep the tuned file only if
it drifted less on all three fresh texts.

| 11.50 GB | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|
| before | 0.1090 ± 0.0018 | 0.0735 ± 0.0017 | 0.0943 ± 0.0018 |
| **after, released** | **0.0975 ± 0.0017** | **0.0720 ± 0.0017** | **0.0910 ± 0.0018** |

- **11% less drift on Wikipedia, 2% on C code and 4% on other code.** The first is well past the error, the other two are within it.
- **Beside Xylolabs' file of the same size**: 15% more drift on Wikipedia, 22% less on C code and 10% less on other code. For plain English theirs is the better file, for code ours.
- **Beside our first file**, which it replaces: 29% and 22% less drift on code, and about level on Wikipedia (3% less, within the error).
- **Beside ISTA DASLab's IQ3_S**, which takes the same room on the card: 9%, 35% and 29% less.
- Unsloth's file of this size came later, in [study 42](#42-every-maker-on-fresh-text): it is closer than ours on Wikipedia and on other code.
- It writes at the same speed as before the tune (99.9%). It got 10 of 10 short questions right and none of its 4 long replies looped, the same as before.
- A file with a new plan has [since replaced it](#46-new-plans-and-a-bigger-importance-matrix-for-glimmer). The old one is in [the page's history](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF/tree/00b1b040453362c5fd2df5f565451151cd0c1c9f).
- It is the first tune that was worth releasing. On two Qwen 4 files it had found nothing.

We also scored both files on 14 programming languages, one public project each, 8 pieces of 2,048 tokens (7 for CUDA). "Clear" means the gap is outside the 95% range of the piece by piece difference:

| Language | WickTrim | Xylolabs, IQ2_XS | Difference |
|---|---|---|---|
| Bash | 0.0299 | 0.0406 | 26% less, clear |
| C++ | 0.0607 | 0.0776 | 22% less, clear |
| Rust | 0.0628 | 0.0795 | 21% less, clear |
| C# | 0.0498 | 0.0613 | 19% less, clear |
| CUDA | 0.0471 | 0.0579 | 19% less |
| TypeScript | 0.0539 | 0.0645 | 16% less, clear |
| C | 0.0687 | 0.0804 | 15% less |
| PowerShell | 0.0488 | 0.0570 | 14% less, clear |
| SQL | 0.0252 | 0.0284 | 11% less, clear |
| Go | 0.1123 | 0.1257 | 11% less, clear |
| JavaScript | 0.0399 | 0.0439 | 9% less |
| Python | 0.0846 | 0.0917 | 8% less, clear |
| Java | 0.0370 | 0.0400 | 7% less |
| HTML and CSS | 0.0951 | 0.0898 | 6% more |

Ours drifts less in 13 of 14, clearly in 9, and 13% less over all of them together (0.0584 ± 0.0009 against 0.0671 ± 0.0008). The samples are small and there are 14 comparisons, so one clear row alone means little.
We measured closeness here, not whether the code works. Script and scores: [`runs/glimmer-tuned`](../runs/glimmer-tuned) ([`glimcode.sh`](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/glimmer-tuned/glimcode.sh), `fresh.json`).

## 42. Every maker on fresh text

Until now our graphs of Glimmer and NemoChonk had gaps: few of Unsloth's files, none of Xylolabs' regular ones, and three of our own Glimmer files scored only on text that had helped with their plans. So we scored 28 files on the three fresh texts of
[study 34](#34-two-files-on-fresh-text). One file of each model had a score there already and came back with the same numbers, so these tables join up with studies 34, 37, 38, 40 and 41. Together they
hold every public file of the two models that we have scored on these texts.

"Xylolabs regular" are the files Xylolabs publish beside their GSQ-RCO ones. They use llama.cpp's types, but Xylolabs chose the mix of types themselves, so they are not llama.cpp's own recipe. They don't say how they round. The one Glimmer file we checked, IQ3_XXS, is not plain llama.cpp rounding.
The llama.cpp files in studies 21 and 27 do follow its recipe. We have not scored those on this text yet.

**Muse Glimmer 1.5 30B**, in order of the graphics memory each file fills. That is the download without the token table, which can stay in ordinary memory. ISTA DASLab keep theirs at full precision, so their downloads are bigger.

| Download | On the card | File | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|---|---|
| 10.99 GB | 8.3 GB | ISTA DASLab, IQ2_XS | 0.3008 ± 0.0040 | 0.2458 ± 0.0043 | 0.2797 ± 0.0042 |
| 11.81 GB | 9.1 GB | ISTA DASLab, IQ2_S | 0.2336 ± 0.0035 | 0.2121 ± 0.0040 | 0.2282 ± 0.0037 |
| 10.67 GB | 9.9 GB | Xylolabs GSQ-RCO, IQ2_XXS | 0.1181 ± 0.0017 | 0.1169 ± 0.0023 | 0.1304 ± 0.0022 |
| 12.63 GB | 9.9 GB | ISTA DASLab, IQ3_XXS | 0.1687 ± 0.0027 | 0.1633 ± 0.0032 | 0.1887 ± 0.0032 |
| 10.74 GB | 10.2 GB | Unsloth, UD-IQ2_XXS | 0.1211 ± 0.0018 | 0.1086 ± 0.0022 | 0.1154 ± 0.0021 |
| 11.14 GB | 10.4 GB | Xylolabs regular, IQ3_XXS | 0.1052 ± 0.0015 | 0.1584 ± 0.0029 | 0.1643 ± 0.0026 |
| 11.48 GB | 10.7 GB | Xylolabs GSQ-RCO, IQ2_XS | 0.0850 ± 0.0013 | 0.0928 ± 0.0019 | 0.1006 ± 0.0018 |
| 11.50 GB | 10.7 GB | **WickTrim, WICK-3-RT-IQ3_XXS** | **0.0975 ± 0.0017** | **0.0720 ± 0.0017** | **0.0910 ± 0.0018** |
| 13.44 GB | 10.8 GB | ISTA DASLab, IQ3_S | 0.1067 ± 0.0018 | 0.1106 ± 0.0024 | 0.1277 ± 0.0024 |
| 11.51 GB | 10.9 GB | Unsloth, UD-IQ2_XS | 0.0851 ± 0.0013 | 0.0769 ± 0.0017 | 0.0820 ± 0.0015 |
| 12.25 GB | 11.5 GB | Unsloth, UD-IQ2_M | 0.0781 ± 0.0012 | 0.0751 ± 0.0017 | 0.0815 ± 0.0015 |
| 12.42 GB | 11.7 GB | Xylolabs GSQ-RCO, IQ3_XXS | 0.0562 ± 0.0009 | 0.0656 ± 0.0015 | 0.0670 ± 0.0013 |
| 12.51 GB | 11.8 GB | Xylolabs regular, IQ3_S | 0.0604 ± 0.0009 | 0.0905 ± 0.0019 | 0.0980 ± 0.0018 |
| 13.68 GB | 13.0 GB | Xylolabs regular, Q3_K_M | 0.0375 ± 0.0006 | 0.0599 ± 0.0014 | 0.0653 ± 0.0013 |
| 14.10 GB | 13.3 GB | Xylolabs GSQ-RCO, Q3_K_XL | 0.0308 ± 0.0006 | 0.0351 ± 0.0010 | 0.0384 ± 0.0008 |
| 14.12 GB | 13.4 GB | Unsloth, UD-Q3_K_XL | 0.0365 ± 0.0006 | 0.0361 ± 0.0010 | 0.0393 ± 0.0009 |
| 15.22 GB | 14.5 GB | Xylolabs regular, IQ4_XS | 0.0203 ± 0.0004 | 0.0341 ± 0.0009 | 0.0353 ± 0.0008 |
| 15.26 GB | 14.5 GB | **WickTrim, WICK-4-R-IQ4_XS** | **0.0238 ± 0.0005** | **0.0308 ± 0.0010** | **0.0339 ± 0.0008** |
| 15.68 GB | 15.0 GB | Unsloth, UD-IQ4_XS | 0.0235 ± 0.0005 | 0.0235 ± 0.0008 | 0.0246 ± 0.0006 |
| 16.93 GB | 16.0 GB | Xylolabs regular, Q4_K_M | 0.0125 ± 0.0002 | 0.0208 ± 0.0006 | 0.0214 ± 0.0005 |
| 16.94 GB | 16.2 GB | **WickTrim, WICK-4-R-Q4_K_M** | **0.0114 ± 0.0002** | **0.0148 ± 0.0006** | **0.0169 ± 0.0004** |
| 19.19 GB | 18.1 GB | Unsloth, UD-Q5_K_M | 0.0069 ± 0.0001 | 0.0084 ± 0.0005 | 0.0081 ± 0.0002 |
| 19.19 GB | 18.3 GB | Xylolabs regular, Q5_K_M | 0.0061 ± 0.0001 | 0.0101 ± 0.0003 | 0.0101 ± 0.0002 |
| 19.81 GB | 18.9 GB | **WickTrim, WICK-5-R-Q5_K_M** | **0.0045 ± 0.0001** | **0.0058 ± 0.0003** | **0.0060 ± 0.0001** |

- The WICK-3-RT row is the file we had then. [Study 46](#46-new-plans-and-a-bigger-importance-matrix-for-glimmer) and [study 48](#48-glimmer-with-our-rounding-and-half-the-stretch) have the ones that came after it, at 10.7, 11.5 and 14.1 GB.
- **11.5 GB: behind, except on C code.** Unsloth's UD-IQ2_XS and Xylolabs' IQ2_XS are both closer on Wikipedia, where ours drifts 15% more than either. On other code ours drifts 11% more than Unsloth's and 10% less than Xylolabs'. On C code it
  drifts 6% and 22% less. Unsloth's file takes 0.2 GB more on the card.
- **15.3 GB: behind a regular file on Wikipedia.** Xylolabs' regular IQ4_XS drifts 0.0203 there and ours 0.0238, 18% more. Ours is 10% closer on C code and level on other code. In study 27 ours was 31% closer than our own llama.cpp file, on the text that helped
  to set our prices, so this is the fairer score. Unsloth's UD-IQ4_XS takes 0.5 GB more on the card and is level on Wikipedia, and ours drifts 31% and 38% more than it on code.
- **16.9 GB: better.** 9%, 29% and 21% less drift than Xylolabs' regular Q4_K_M, for 0.2 GB more on the card.
- **19.8 GB: the closest file, and the biggest.** 26% to 42% less drift than Xylolabs' regular Q5_K_M and 26% to 35% less than Unsloth's. Both are 0.6 GB smaller.
- **Between 12 and 14 GB** we had released nothing, and Xylolabs' two GSQ-RCO files were the closest.

**NemoChonk Nano 95B-A7B Preview**

| Download | File | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|---|
| 26.76 GB | Unsloth, UD-IQ2_XXS | 0.2629 ± 0.0032 | 0.3355 ± 0.0049 | 0.2456 ± 0.0038 |
| 27.32 GB | **WickTrim, WICK-27GB-R-IQ2_XXS** | **0.1280 ± 0.0016** | **0.2145 ± 0.0035** | **0.1711 ± 0.0029** |
| 28.21 GB | Xylolabs GSQ-RCO, IQ2_XXS | 0.1331 ± 0.0019 | 0.8383 ± 0.0081 | 0.5261 ± 0.0061 |
| 28.21 GB | Xylolabs regular, IQ2_XXS | 0.6153 ± 0.0055 | 0.7107 ± 0.0080 | 0.6041 ± 0.0069 |
| 29.83 GB | **WickTrim, WICK-2-R-IQ2_XXS** | **0.1143 ± 0.0015** | **0.1997 ± 0.0033** | **0.1596 ± 0.0028** |
| 32.44 GB | Xylolabs GSQ-RCO, IQ2_XS | 0.0873 ± 0.0014 | 0.7247 ± 0.0074 | 0.4062 ± 0.0051 |
| 33.99 GB | **WickTrim, WICK-34GB-R-IQ2_M** | **0.0709 ± 0.0010** | **0.1438 ± 0.0026** | **0.1084 ± 0.0020** |
| 37.03 GB | Xylolabs GSQ-RCO, IQ2_M | 0.0557 ± 0.0009 | 0.5175 ± 0.0060 | 0.2938 ± 0.0041 |
| 38.33 GB | Unsloth, UD-Q2_K_XL | 0.0591 ± 0.0010 | 0.1042 ± 0.0020 | 0.0729 ± 0.0015 |
| 39.99 GB | **WickTrim, WICK-40GB-R-IQ3_XXS** | **0.0322 ± 0.0005** | **0.0760 ± 0.0016** | **0.0573 ± 0.0013** |
| 40.60 GB | Xylolabs regular, IQ3_XXS | 0.0956 ± 0.0013 | 0.1963 ± 0.0032 | 0.1454 ± 0.0026 |
| 41.38 GB | Xylolabs GSQ-RCO, IQ3_XXS | 0.0372 ± 0.0006 | 0.0793 ± 0.0016 | 0.0604 ± 0.0012 |
| 41.40 GB | Unsloth, UD-IQ3_XXS | 0.0509 ± 0.0009 | 0.0887 ± 0.0017 | 0.0615 ± 0.0014 |
| 44.18 GB | Xylolabs GSQ-RCO, IQ3_S | 0.0233 ± 0.0004 | 0.0542 ± 0.0011 | 0.0419 ± 0.0009 |
| 45.92 GB | **WickTrim, WICK-46GB-R-IQ3_M** | **0.0187 ± 0.0003** | **0.0478 ± 0.0011** | **0.0347 ± 0.0008** |
| 49.80 GB | Xylolabs GSQ-RCO, Q3_K_XL | 0.0082 ± 0.0001 | 0.0150 ± 0.0004 | 0.0118 ± 0.0003 |
| 49.91 GB | Unsloth, UD-Q3_K_XL | 0.0092 ± 0.0002 | 0.0148 ± 0.0003 | 0.0104 ± 0.0003 |

- **27.3 GB**: 79%, 70% and 72% less drift than Xylolabs' regular IQ2_XXS, which is 0.9 GB bigger. The rivals of that size are in [study 37](#37-nemochonk-with-smaller-types-outside-the-experts).
- **32 to 38 GB.** Xylolabs' GSQ-RCO IQ2_XS and IQ2_M do well on Wikipedia and badly on code, at 3 to 5 times the drift of our 34 GB file. Unsloth's 38.33 GB file has no such weak spot. Our 39.99 GB file drifts 46%, 27% and 21% less than it, for 1.7 GB more.
- **40 GB**: 66%, 61% and 61% less drift than Xylolabs' regular IQ3_XXS, which is 0.6 GB bigger.
- **44 to 46 GB: close to a tie.** Our 45.92 GB file drifts 20%, 12% and 17% less than Xylolabs' IQ3_S, and is 1.7 GB bigger. The line between our own sizes puts us about level at theirs. That is an estimate, not a test.
- **50 GB: far behind.** Both rivals' Q3_K_XL files drift about half as much as our biggest file on Wikipedia and about a third as much on code. Ours is 4 GB smaller, and we have nothing nearer.
- Script and scores: [`runs/every-maker`](../runs/every-maker).

## 43. Where Glimmer's Wikipedia loss comes from

[Study 40](#40-glimmer-planned-again-at-three-sizes)'s file was behind Xylolabs' on fresh Wikipedia text and ahead on code. A finished file is a plan, which gives each weight its type, and a rounding. So we wrote both plans, ours and Xylolabs' types, with
llama.cpp's ordinary rounding, and scored them beside the two finished files. "Finished" here is before the forward tune of study 41.

| | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|
| **11.5 GB** | | | |
| our plan, ordinary rounding | **0.0918** | **0.0869** | **0.0972** |
| Xylolabs' types, ordinary rounding | 0.0956 | 0.0968 | 0.1049 |
| our plan, our rounding | 0.1090 | **0.0735** | **0.0943** |
| Xylolabs' finished file | **0.0850** | 0.0928 | 0.1006 |
| **12.4 GB** | | | |
| our plan, ordinary rounding | 0.0656 | **0.0601** | 0.0679 |
| Xylolabs' types, ordinary rounding | 0.0632 | 0.0659 | 0.0697 |
| our plan, our rounding | 0.0747 | **0.0515** | 0.0662 |
| Xylolabs' finished file | **0.0562** | 0.0656 | 0.0670 |

- **The plan is not the problem at 11.5 GB.** With the same ordinary rounding it drifts 4%, 10% and 7% less than Xylolabs' types. At 12.4 GB it is 9% ahead on C code and level on the other two.
- **The rounding is.** Ours added 19% on Wikipedia at 11.5 GB and took 15% and 3% off on code. Xylolabs' took off 11%, 4% and 4%.

Then we rounded three layers (8, 26 and 43) with other texts, and scored them with the rest of the model at full size:

| Three layers alone | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|
| ordinary rounding | 0.00633 | 0.00772 | 0.00725 |
| ours, study 40's text | 0.00598 | 0.00619 | 0.00642 |
| ours, a general text: 60% prose, 40% code in 14 languages | **0.00542** | 0.00624 | 0.00585 |
| ours, a coder text: 35% prose, 65% code in the same languages | **0.00541** | **0.00593** | **0.00568** |

- **More varied text looked better**, by 9% on Wikipedia against the old text.
- **But three layers can't promise a whole file.** With the old text too they came out 6% closer than ordinary rounding on Wikipedia, and the whole file 19% further. Hence study 44, and later [47](#47-rows-stretched-back-to-full-length) and [48](#48-glimmer-with-our-rounding-and-half-the-stretch).
- Script, plans and scores: [`runs/glimmer-why`](../runs/glimmer-why) ([`glimwhy.sh`](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-why/glimwhy.sh), `result.json`).

## 44. Glimmer rounded again with more varied text

The same 11.5 GB plan with the coder text of study 43, this time in the whole file, with a check after a quarter of the layers. We had decided beforehand to stop if it was no closer on Wikipedia than the old rounding of the same layers.

| After a quarter of the layers | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|
| ordinary rounding | 0.0918 ± 0.0014 | 0.0869 ± 0.0019 | 0.0972 ± 0.0018 |
| those layers with study 40's text | 0.0911 ± 0.0014 | | |
| those layers with the coder text | 0.0914 ± 0.0014 | 0.0810 ± 0.0018 | 0.0919 ± 0.0017 |

- **No gain on Wikipedia**: level with the old rounding and with ordinary rounding. So we stopped, and nothing was published. On code it was 7% and 5% closer than ordinary rounding.
- **The old rounding shows no loss on these layers either.** Its 19% must come from the other three quarters, or from all of them together. We don't know which yet. [Study 48](#48-glimmer-with-our-rounding-and-half-the-stretch) found a way around it.
- The file on the model page stayed the one of [study 41](#41-forward-tune-on-the-remade-glimmer-file), until [study 46](#46-new-plans-and-a-bigger-importance-matrix-for-glimmer).
- Script and scores: [`runs/glimmer-why`](../runs/glimmer-why) ([`glimagain.sh`](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-why/glimagain.sh), `again.json`).

## 45. Every maker on Qwen 4

We added Unsloth's files, Xylolabs' regular files (as in study 42, their own mix of types, not labelled GSQ-RCO) and our own Q5_K_M file to the comparison of [study 30](#30-qwen-4-beside-public-gsq-rco-files) and [study 35](#35-four-more-sizes-of-qwen-4). It is the same test: wikitext-2
and llama.cpp's own code, which our plans did not use, and the same 8-bit word table in every file. Our 3-bit file was scored again and gave the same numbers. The llama.cpp rows are its own recipe with our joining matrices, from studies [24](#24-qwen-4-with-better-joining-matrices)
and 35. They used their own 4-bit word table, which adds about 0.003 at most.

"On the card" is the file without the word table, the token table and the draft layer, which can stay in ordinary memory.

| On the card | Model part | File | KLD, wikitext-2 | KLD, source code |
|---|---|---|---|---|
| 11.1 GB | 11.88 GB | Unsloth, UD-IQ2_XXS | 0.1888 ± 0.0021 | 0.1594 ± 0.0027 |
| 11.9 GB | 13.39 GB | ISTA DASLab, IQ2_S | 0.2056 ± 0.0026 | 0.2102 ± 0.0041 |
| 11.9 GB | 12.56 GB | **WickTrim, WICK-24GB-R-IQ2_M** | **0.1812 ± 0.0023** | **0.2015 ± 0.0038** |
| 12.0 GB | | llama.cpp's recipe, IQ2_M | 0.3745 | 0.3247 |
| 12.2 GB | 12.95 GB | Unsloth, UD-IQ2_XS | 0.1568 ± 0.0018 | 0.1384 ± 0.0025 |
| 12.5 GB | 13.39 GB | Xylolabs GSQ-RCO, IQ2_S | 0.1785 ± 0.0024 | 0.1839 ± 0.0037 |
| 13.0 GB | 14.46 GB | ISTA DASLab, Q2_K_XL | 0.1543 ± 0.0020 | 0.1652 ± 0.0034 |
| 13.0 GB | 14.46 GB | ISTA DASLab, Q3_K_XXS | 0.1963 ± 0.0026 | 0.2135 ± 0.0042 |
| 13.0 GB | 13.57 GB | **WickTrim, WICK-25GB-R-Q2_K** | **0.1394 ± 0.0019** | **0.1689 ± 0.0033** |
| 13.2 GB | 14.02 GB | Unsloth, UD-IQ2_S | 0.1264 ± 0.0015 | 0.1187 ± 0.0022 |
| 13.3 GB | | llama.cpp's recipe, Q2_K | 0.3649 | 0.3333 |
| 13.6 GB | 14.46 GB | Xylolabs GSQ-RCO, Q2_K_XL | 0.1395 ± 0.0019 | 0.1474 ± 0.0030 |
| 14.0 GB | 14.57 GB | **WickTrim, WICK-3-R-IQ3_XXS** | **0.1073 ± 0.0015** | **0.1313 ± 0.0027** |
| 14.0 GB | | llama.cpp's recipe, IQ3_XXS | 0.2354 | 0.2349 |
| 14.0 GB | 15.54 GB | ISTA DASLab, IQ3_XXS | 0.1165 ± 0.0016 | 0.1284 ± 0.0027 |
| 14.3 GB | 15.09 GB | Unsloth, UD-IQ2_M | 0.1041 ± 0.0013 | 0.1000 ± 0.0019 |
| 14.6 GB | 15.54 GB | Xylolabs GSQ-RCO, IQ3_XXS | 0.1054 ± 0.0015 | 0.1166 ± 0.0025 |
| 14.8 GB | 15.65 GB | Xylolabs regular, IQ2_M | 0.1054 ± 0.0015 | 0.1145 ± 0.0024 |
| 15.1 GB | 15.72 GB | **WickTrim, WICK-27GB-R-IQ3_S** | **0.0849 ± 0.0012** | **0.1055 ± 0.0023** |
| 15.1 GB | 16.61 GB | ISTA DASLab, IQ3_S | 0.0935 ± 0.0014 | 0.1066 ± 0.0023 |
| 15.5 GB | | llama.cpp's recipe, IQ3_S | 0.1688 | 0.1664 |
| 15.7 GB | 16.61 GB | Xylolabs GSQ-RCO, IQ3_S | 0.0848 ± 0.0013 | 0.0939 ± 0.0020 |
| 15.8 GB | 16.72 GB | Xylolabs regular, Q2_K | 0.0894 ± 0.0013 | 0.1040 ± 0.0023 |
| 16.4 GB | 17.21 GB | Unsloth, UD-IQ3_XXS | 0.0709 ± 0.0009 | 0.0647 ± 0.0013 |
| 16.9 GB | 17.76 GB | Xylolabs regular, IQ3_XXS | 0.0709 ± 0.0010 | 0.0680 ± 0.0014 |
| 17.0 GB | | llama.cpp's recipe, Q3_K_M | 0.1484 | 0.1506 |
| 17.3 GB | 18.77 GB | ISTA DASLab, Q3_K_XL | 0.0697 ± 0.0011 | 0.0828 ± 0.0019 |
| 17.3 GB | 17.88 GB | **WickTrim, WICK-29GB-R-Q3_K_M** | **0.0571 ± 0.0008** | **0.0677 ± 0.0015** |
| 17.4 GB | 18.29 GB | Unsloth, UD-IQ3_S | 0.0597 ± 0.0008 | 0.0605 ± 0.0013 |
| 17.9 GB | 18.84 GB | Xylolabs regular, IQ3_S | 0.0589 ± 0.0009 | 0.0662 ± 0.0015 |
| 18.9 GB | 19.55 GB | **WickTrim, WICK-4-R-IQ4_XS** | **0.0458 ± 0.0007** | **0.0526 ± 0.0013** |
| 18.9 GB | | llama.cpp's recipe, IQ4_XS | 0.0871 | 0.0881 |
| 19.0 GB | 19.92 GB | Xylolabs regular, Q3_K_M | 0.0498 ± 0.0008 | 0.0527 ± 0.0012 |
| 19.4 GB | 20.92 GB | ISTA DASLab, Q4_K_S | 0.0444 ± 0.0007 | 0.0507 ± 0.0012 |
| 19.6 GB | 20.52 GB | Unsloth, UD-IQ4_XS | 0.0483 ± 0.0007 | 0.0485 ± 0.0011 |
| 20.1 GB | 21.02 GB | Xylolabs regular, IQ4_XS | 0.0448 ± 0.0007 | 0.0495 ± 0.0012 |
| 21.1 GB | | llama.cpp's recipe, Q4_K_M | 0.0753 | 0.0778 |
| 21.4 GB | 22.22 GB | **WickTrim, WICK-4-R-Q4_K_M** | **0.0339 ± 0.0006** | **0.0376 ± 0.0009** |
| 22.7 GB | 23.66 GB | Unsloth, UD-Q4_K_M | 0.0342 ± 0.0006 | 0.0345 ± 0.0008 |
| 23.3 GB | 24.24 GB | Xylolabs regular, Q4_K_M | 0.0322 ± 0.0005 | 0.0348 ± 0.0009 |
| 24.8 GB | 25.45 GB | **WickTrim, WICK-5-R-Q5_K_M** | **0.0291 ± 0.0005** | **0.0300 ± 0.0008** |
| 24.8 GB | | llama.cpp's recipe, Q5_K_M | 0.0407 | 0.0456 |
| 26.5 GB | 27.60 GB | Xylolabs regular, Q5_K_M | 0.0246 ± 0.0004 | 0.0260 ± 0.0006 |

- **On wikitext, ours are the closest for their size.** No file here that takes the same room on the card or less drifts less than ours, at any of our eight sizes.
- **On code, smaller Unsloth files beat our five smallest.** Ours drift 26%, 22%, 11%, 6% and 5% more than Unsloth files that take 0.7 to 0.9 GB less. The last gap is only just past the error. On wikitext ours drift 4% to 20% less than those same files.
- **At 12 and 13 GB, a little more room favours Unsloth on both texts.** UD-IQ2_XS takes 0.2 GB more than our smallest file and UD-IQ2_S 0.3 GB more than our second. Ours drift 16% and 10% more than them on wikitext, and 46% and 42% more on code.
- **From 19 GB up, ours are the closest for their size on both texts.** At 19 GB ours drifts 8% less than Xylolabs' regular Q3_K_M on wikitext and is level on code. ISTA DASLab's Q4_K_S, 0.5 GB bigger, is slightly ahead of ours on both.
- **Nobody has a file at our two biggest sizes.** The next ones up take 1.4 to 1.9 GB more and drift 5% to 15% less, except that Unsloth's Q4_K_M is level with ours on wikitext.
- **We don't know why code lags.** The prices came from our own job text and wikitext-2, about half each. Whether they, the types or the rounding cause it is unproven in our lab, as we have yet to test.
- Script and scores: [`runs/every-maker`](../runs/every-maker) (`qwen4.json`).

## 46. New plans and a bigger importance matrix for Glimmer

A third try at Glimmer, this time without our learned rounding or the forward tune. Every file here has llama.cpp's ordinary rounding. The texts are the fresh ones of [study 34](#34-two-files-on-fresh-text), and the plan of study 40 came back with the same scores,
so these tables join up with study 42. Two runs on an A100.

**What changed.** Unsloth's files keep the token table at Q3_K and the output layer at IQ3_S. Ours had Q4_K and Q5_K. Doing as they do frees 0.53 GB for the layers. On its own, with nothing else changed, it added 12%, 7% and 8% to the drift. Then we made a bigger importance matrix, from 393,000 tokens
instead of 131,000, that covers the output layer too.

| 11.50 GB, ordinary rounding | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|
| the plan of study 40, first matrix | 0.0918 ± 0.0014 | 0.0869 ± 0.0019 | 0.0972 ± 0.0018 |
| the new plan, first matrix | 0.0861 ± 0.0013 | 0.0759 ± 0.0017 | 0.0859 ± 0.0016 |
| the new plan, Unsloth's matrix | 0.0855 ± 0.0013 | 0.0725 ± 0.0016 | 0.0808 ± 0.0015 |
| **the new plan, our bigger matrix, released** | **0.0818 ± 0.0013** | **0.0701 ± 0.0015** | **0.0809 ± 0.0015** |
| Unsloth's types, our first matrix | 0.0998 ± 0.0014 | 0.0929 ± 0.0019 | 0.1026 ± 0.0018 |

The three files we released, beside the ones nearest in size. The 10.67 and 11.50 GB ones were [replaced the same day](#48-glimmer-with-our-rounding-and-half-the-stretch), under the same names:

| Download | On the card | File | KLD, Wikipedia | KLD, C code | KLD, other code |
|---|---|---|---|---|---|
| 10.67 GB | 9.9 GB | Xylolabs GSQ-RCO, IQ2_XXS | 0.1181 ± 0.0017 | 0.1169 ± 0.0023 | 0.1304 ± 0.0022 |
| 10.67 GB | 10.1 GB | **WickTrim, WICK-10.7GB-IQ2_XXS** | **0.1125 ± 0.0016** | **0.0980 ± 0.0020** | **0.1113 ± 0.0020** |
| 10.74 GB | 10.2 GB | Unsloth, UD-IQ2_XXS | 0.1211 ± 0.0018 | 0.1086 ± 0.0022 | 0.1154 ± 0.0021 |
| 11.48 GB | 10.7 GB | Xylolabs GSQ-RCO, IQ2_XS | 0.0850 ± 0.0013 | 0.0928 ± 0.0019 | 0.1006 ± 0.0018 |
| 11.50 GB | 10.9 GB | **WickTrim, WICK-11.5GB-IQ3_XXS** | **0.0818 ± 0.0013** | **0.0701 ± 0.0015** | **0.0809 ± 0.0015** |
| 11.51 GB | 10.9 GB | Unsloth, UD-IQ2_XS | 0.0851 ± 0.0013 | 0.0769 ± 0.0017 | 0.0820 ± 0.0015 |
| 14.10 GB | 13.3 GB | Xylolabs GSQ-RCO, Q3_K_XL | 0.0308 ± 0.0006 | 0.0351 ± 0.0010 | 0.0384 ± 0.0008 |
| 14.10 GB | 13.3 GB | **WickTrim, WICK-14.1GB-R-Q3_K_M** | **0.0344 ± 0.0007** | **0.0263 ± 0.0008** | **0.0321 ± 0.0007** |
| 14.12 GB | 13.4 GB | Unsloth, UD-Q3_K_XL | 0.0365 ± 0.0006 | 0.0361 ± 0.0010 | 0.0393 ± 0.0009 |

- **10.7 GB: the closest of its size.** 7%, 10% and 4% less drift than Unsloth's, and 5%, 16% and 15% less than Xylolabs'. The 4% is within the error.
- **11.5 GB: the closest, by a little.** 4%, 9% and 1% less than Unsloth's. The 4% is borderline and the 1% is a tie. Against Xylolabs' it is 4%, 24% and 20% less.
- **It replaces the file of [study 41](#41-forward-tune-on-the-remade-glimmer-file)**, with 16% less drift on Wikipedia, 11% less on other code and about the same on C code. A better plan with ordinary rounding beat the older plan with our rounding and the forward tune.
- **14.1 GB: a split.** This is the file of [study 40](#40-glimmer-planned-again-at-three-sizes), with the older plan and our learned rounding. The new plan drifted the same on average (0.0310 against 0.0309): 6% less on Wikipedia, 11% more on C code. So we kept what we had. Beside Xylolabs' it
  drifts 11% more on Wikipedia, and 25% and 17% less on code.
- **How they were picked.** No plan, price or matrix read the fresh texts, but we chose between versions by their scores on them. Small leads may be partly luck. The prices were tuned with our two usual texts, so we give no scores on those for the new plans.
- **They answer.** Each got 10 of 10 short questions right, and none of its 4 long replies looped. The 10.7 and 11.5 GB files write at 103% and 104% of the speed of Xylolabs' regular IQ3_XXS file, and the 14.1 GB one at 98% of llama.cpp's Q3_K_M.
- **The planner is still too hopeful.** In the second run the files drifted a median of 18% more than forecast.
- **What is left of Unsloth's lead.** With their types and our first matrix, drift was 17% to 25% above their own file. Their matrix explains only part of that. The rest is probably how they round, which we have not confirmed.
- None of the three has run on a 12 or 16 GB card yet.
- All three plans can be [looked up](reproduce.md#1-the-published-plans). Plans and scores: [`runs/glimmer-new-plans`](../runs/glimmer-new-plans), [`glimmer-new-plans`](../runs/scores/glimmer-new-plans-wiki-new.tsv).

## 47. Rows stretched back to full length

Our learned rounding looks for the smallest error on the inputs it has seen. At 2 and 3 bits that leaves each row of weights shorter than the full model's row: 10% to 12% shorter with IQ2_XXS, 8% to 9% with IQ2_XS, about 3% with IQ3_XXS and 14% with Q2_0.
From 4 bits up it is under 1%. This is not a bug. On Qwen3-0.6B, measured the way the rounding weighs error, each matrix we checked was already at its best length, and stretching a single one always added error to it.

A row's length can be put back by changing only the scales of its blocks, so the size, the types and the speed stay the same. We stretched 18 finished files all the way back to full length. Glimmer and NemoChonk were scored on the fresh texts of [study 34](#34-two-files-on-fresh-text),
Qwen 4 and Cascade on wikitext-2 and our engine's source code.

| Model | Files | Average drift after the stretch |
|---|---|---|
| Glimmer 1.5 30B, 11.5 GB of study 40, before its forward tune | 1 | **12% less** (Wikipedia 21%, C code 3%, other code 9%) |
| Glimmer 1.5 30B, 14.1 GB | 1 | level |
| Glimmer 1.5 30B, 10.7 and 11.5 GB of study 46, ordinary rounding | 2 | level |
| NemoChonk 95B, 27.3, 29.8 and 34 GB | 3 | 1% less |
| NemoChonk 95B, 40 and 46 GB | 2 | level |
| Qwen 4 35B, 24.1, 25.1, 26.1 and 27.2 GB | 4 | **4% to 10% more** |
| Qwen 4 35B, 29.4 GB | 1 | level |
| Cascade 3 30B, 14.3, 15.2, 16 and 17 GB | 4 | **25% to 37% more** |

- **It is not a step to use everywhere.** It clearly helped one file out of 18, and did real harm on Cascade. We don't know why Glimmer differs.
- None of these files was released. We tried only the full stretch here, not half.
- Scripts and scores: [`runs/stretch`](../runs/stretch) (`scores.tsv` for NemoChonk, Qwen 4 and Cascade) and [`glimmer-stretch`](../runs/scores/glimmer-stretch-wiki-new.tsv) for Glimmer.

## 48. Glimmer with our rounding and half the stretch

The 10.7 and 11.5 GB files of [study 46](#46-new-plans-and-a-bigger-importance-matrix-for-glimmer) had good plans and ordinary rounding. Here both plans got our learned rounding, on 328,000 tokens of prose and code in 14 programming languages. After a quarter of the layers of the 11.5 GB file we scored three choices:
no stretch, half and full. Half and full came out level (0.0741 and 0.0742 on average, against 0.0749 for none), and we used half on the finished files.

| File | KLD, Wikipedia | KLD, C code | KLD, other code | Average |
|---|---|---|---|---|
| 11.50 GB, ordinary rounding (study 46) | 0.0818 ± 0.0013 | 0.0701 ± 0.0015 | 0.0809 ± 0.0015 | 0.0776 |
| 11.50 GB, our rounding, no stretch | 0.0910 ± 0.0016 | 0.0646 ± 0.0015 | 0.0703 ± 0.0015 | 0.0753 |
| **11.50 GB, our rounding, half the stretch, released** | **0.0791 ± 0.0014** | **0.0623 ± 0.0015** | **0.0659 ± 0.0013** | **0.0691** |
| Unsloth, UD-IQ2_XS, 11.51 GB | 0.0851 ± 0.0013 | 0.0769 ± 0.0017 | 0.0820 ± 0.0015 | 0.0813 |
| Xylolabs GSQ-RCO, IQ2_XS, 11.48 GB | 0.0850 ± 0.0013 | 0.0928 ± 0.0019 | 0.1006 ± 0.0018 | 0.0928 |
| 10.67 GB, ordinary rounding (study 46) | 0.1125 ± 0.0016 | 0.0980 ± 0.0020 | 0.1113 ± 0.0020 | 0.1073 |
| 10.67 GB, our rounding, no stretch | 0.1267 ± 0.0020 | 0.0870 ± 0.0020 | 0.0952 ± 0.0018 | 0.1030 |
| **10.67 GB, our rounding, half the stretch, released** | **0.1083 ± 0.0018** | **0.0845 ± 0.0020** | **0.0910 ± 0.0018** | **0.0946** |
| Unsloth, UD-IQ2_XXS, 10.74 GB | 0.1211 ± 0.0018 | 0.1086 ± 0.0022 | 0.1154 ± 0.0021 | 0.1150 |
| Xylolabs GSQ-RCO, IQ2_XXS, 10.67 GB | 0.1181 ± 0.0017 | 0.1169 ± 0.0023 | 0.1304 ± 0.0022 | 0.1218 |

- **Both are the closest files of their size that we've scored.** On average they drift 15% and 18% less than Unsloth's, and 26% and 22% less than Xylolabs', at 11.5 and 10.7 GB.
- **The gain is on code.** Against the files they replace, the 11.5 GB one drifts 11% and 19% less on C and other code, and the 10.7 GB one 14% and 18% less. On Wikipedia it is 3% and 4%, which is within the error, so we call it level.
- **At 11.5 GB, Wikipedia is also level with Unsloth's.** The difference is 7% in our favour, but it varies too much from piece to piece to count. Every other lead over the two makers is clear.
- **Without the stretch, the rounding fails again.** It adds 11% and 13% to the Wikipedia drift. With half of it that loss is gone, and code improves a little more.
- **A quarter of the layers can't settle the stretch.** The three choices were almost level there, yet on the finished files half against none was worth 8%. We have not tried the full stretch on the finished files, so half may not be the best.
- **How they were picked.** The stretch was chosen from three by scores on these same three texts, and the plans were chosen by them too. The leads on code are far bigger than that choice could explain, but small differences may be partly luck.
- **They answer.** Both got 10 of 10 short questions right, and none of their 4 long replies looped.
- **Speed was not timed again.** The files of study 46 have the same sizes and types. Neither new file has run on a 12 or 16 GB card yet.
- **Names.** They kept the names of the files they replaced, so they have no R although they use our learned rounding.
- The plans are those of study 46 and can be [looked up](reproduce.md#1-the-published-plans). The scaling script and scores: [`runs/glimmer-two`](../runs/glimmer-two), [`glimmer-two`](../runs/scores/glimmer-two-wiki-new.tsv).

## 49. The program, start to finish, on a whole small model

*25 December 2026.* The first run of `wicktrim make` on a whole model since every part is tested: Qwen3 0.6B at 346 MB, against six files of that size from other makers and llama.cpp's own planner. All 197 parts were tested alone at 24 types on Wikipedia
and code, 9,456 readings, on a home graphics card in 22 minutes. The rest ran on four processor cores. KL divergence from the full model on 32 pieces of 2,048 tokens of each text, inside the model's own chat turn. Lower is closer. No price, plan or rounding was made on these pieces, but the check before the rounding read the same ones, as pass or fail.

| File | Size | Wikipedia | Code |
|---|---|---|---|
| **Ours, with our rounding** | 345.9 MB | **0.0492 ± 0.0004** | **0.0339 ± 0.0005** |
| Ours, ordinary rounding | 345.9 MB | 0.0705 ± 0.0006 | 0.0496 ± 0.0007 |
| llama.cpp's own planner | 345.8 MB | 0.0809 ± 0.0007 | 0.0587 ± 0.0008 |
| Unsloth Q3_K_M | 347.1 MB | 0.2283 ± 0.0018 | 0.1775 ± 0.0019 |
| llama.cpp's stock IQ3_M | 336.0 MB | 0.2520 ± 0.0018 | 0.1740 ± 0.0019 |
| bartowski IQ3_XXS | 345.9 MB | 0.6941 ± 0.0045 | 0.5807 ± 0.0053 |
| mradermacher i1-IQ3_XXS | 345.9 MB | 0.6985 ± 0.0046 | 0.5921 ± 0.0054 |
| bartowski Q2_K | 347.3 MB | 0.8787 ± 0.0057 | 0.8214 ± 0.0067 |
| mradermacher i1-Q2_K | 347.3 MB | 0.8852 ± 0.0057 | 0.8369 ± 0.0068 |
| mradermacher Q2_K | 347.3 MB | 3.1067 ± 0.0134 | 2.7815 ± 0.0158 |

- **It won on both texts before any rounding**, which is what the rule asks: 13% and 16% less drift than llama.cpp's planner, 69% and 72% less than Unsloth's file.
- **Our rounding took off another 30% and 32%**, so the finished file drifts 39% and 42% less than llama.cpp's planner. That planner's file has ordinary rounding, so only the first lead is the plan's.
- **llama.cpp's planner and Unsloth's file are the fair rivals.** The other five hold the word table twice, once more as the output layer, which takes 107 to 128 MB of their 346 and leaves less for the rest.
- **The parts added up.** Four whole layouts came out at 0.97 to 1.03 times the sum of their parts, and the plan's own whole model at 0.99.
- **Three layers foretold the rounding roughly:** 36% on both texts there.
- Plan, scores and report: [`runs/qwen06-program`](../runs/qwen06-program).
- **It isn't the fastest.** On four processor cores it writes 41.9 tokens a second: 95% of llama.cpp's planner's file, 96% of Unsloth's and 90% of bartowski's Q2_K, a hair under our own bar of 90% of every file, so the program's verdict was "slower". Timed twice more, it was at 88% and 91% of that Q2_K.
- **What it doesn't show.** One small model at one size, on Wikipedia and code only. The five newer texts were added after it had started. This is closeness, not jobs, and speed was timed on one processor only. The planner has changed since: it now reads the rivals' layouts first and plans for a lead on every text.

## 50. Prices from real tests or from a calculation

What is a real test of a part worth? We planned a file at the exact size of each of six Unsloth files of Qwen3 0.6B, each time with the prices from another source, and scored them on 30 pieces of text that no plan had read: Wikipedia, code, medicine, science, math and tool calls.

The calculation here is simpler than ours: the rounding error of each part, weighed by the importance matrix. It leaves out the output side ([the formula we use](method.md) has it), so **this says nothing direct about our own formula**, which we have not put through this comparison.

| Size | Unsloth's file | Every part tested at every type | One test a part | Calculated, no tests |
|---|---|---|---|---|
| 215 MB | 6.32 | **0.672** | 0.703 | 0.795 |
| 234 MB | 2.15 | **0.434** | 0.446 | 0.475 |
| 282 MB | 0.518 | **0.178** | 0.181 | 0.207 |
| 302 MB | 0.592 | 0.125 | **0.123** | 0.156 |
| 357 MB | 0.149 | **0.049** | 0.050 | 0.071 |
| 405 MB | 0.0445 | **0.0228** | 0.0233 | 0.0383 |

The numbers are the mean KL divergence over the pieces and the six kinds of text (geometric mean, so that one hard piece doesn't decide).

- **One real test of each part is most of the gain.** It costs 1.9% more drift than testing everything (0.9% to 2.9%). 28 parts and the word embeddings were tested at every type, every other part once, and the missing types were filled in from the pattern of those 28. The simple calculation costs 28.9% more (27.3% to 30.5%).
- **Testing four layers and assuming the rest costs 7.4%** (6.3% to 8.4%). That is the nearest thing here to how our large models were corrected, though their prices started from our own formula.
- **Read more than one kind of text.** Plans read only on Wikipedia drift 5% more on code. Plans read only on code drift 5% more on Wikipedia.
- **The lead is the plan, not the rounding.** All our files here have ordinary rounding. Unsloth's types with that rounding land within 2% of their files on average.
- **"Every type" means 13 of the 24.** We dropped the others after seeing this model's tests.
- **Scored by our own reader, not llama.cpp.** We also wrote four of these files out as GGUF, at 234 and 282 MB, and scored them in our engine. They came out in the same order.
- Scores for every piece, the plans, and a script that prints this table: [`runs/plan-method`](../runs/plan-method).

## 51. Planned expert types against one type for all

The same question on a model with experts, Granite 1B. Only its 72 expert matrices could change, the rest stayed at full size. There were four types to choose from and four budgets from 2.06 to 3.6 bits a weight, scored on 16 pieces of the same six kinds of text.
At two of the budgets a plain file fits, with every expert matrix at one type.

| How the file was planned | Against the plain IQ2_XXS file, 2.06 bits | Against the plain IQ3_XXS file, 3.06 bits |
|---|---|---|
| Every part tested at every type | **3.6% more** (1.6 to 5.4) | **2.0% more** (0.2 to 3.8) |
| One test a part | 7.3% more (5.0 to 9.7) | 2.0% more (0.2 to 3.8) |
| Every part tested, averaged with prices from a squeezed model | 1.1% less (2.9 less to 0.7 more) | 5.1% more (2.8 to 7.4) |

- **The plan lost.** With every test made, it drifted 2.8% more than the plain file on average (1.9% to 3.6%). None of the other ways of planning we tried clearly beat the plain file at either size.
- **Why, most likely:** with only the experts to change and four types to choose from, there was little to win. We have not tested that explanation.
- **From now on a plain file belongs among the rivals** wherever one fits the budget.
- These are scores from our own reader too. No file was written out. Scores and plans: [`runs/plan-method`](../runs/plan-method).

## 52. Prices from a squeezed model, and from whole files

Three ideas for better prices, on the models and texts of studies 50 and 51.

- **Test each part in a model that is already squeezed.** The whole model starts at a low type and one part moves. Averaged into the prices, this did nothing on Qwen3 0.6B (0.1% less drift, within the error). On Granite it took off 3.8% at 2.06 and 2.5 bits and added 2.1% at 3.06 and 3.6 bits.
- **Learn from whole files.** On Qwen3 0.6B the forecasts of 16 files kept aside missed by about 8%. One shared correction for size cut that to about 4%. Correcting each part on its own made it worse, about 5%.
- **Make eight files and keep the best.** On 8 short pieces of text the pick looked up to 8% better. On 30 fresh ones it was 0.3% better, within the error.

One dense model and one model with experts, both small. Whether any of this carries over to a large model is unproven in our lab, as we have yet to test. Scores and plans: [`runs/plan-method`](../runs/plan-method).

## 53. Dory2.0, every part tested at every size

The first full use of the method on a model we published: a looped 4B model by NVIDIA. Each of its 468 parts was squeezed alone to every type it can take, 12,632 tests, on six kinds of text at two loops. Three plans came from those tests, each no bigger than Xylolabs' file of the same type name. Then we searched for a better rounding and scored everything on new text: 24 pieces each of five kinds and 60 of tool calls, 134,876 scored words that no plan and no rounding had read.

| file | average KLD | Wikipedia | code | medicine | science | math | tool calls |
|---|---|---|---|---|---|---|---|
| **ours, 2.4 GB** | **0.0094** | **0.0134** | **0.0104** | **0.0091** | **0.0099** | **0.0078** | **0.0057** |
| Xylolabs IQ4_XS, 2.4 GB | 0.0119 | 0.0146 | 0.0141 | 0.0123 | 0.0123 | 0.0114 | 0.0068 |
| our 2.4 GB plan, ordinary rounding | 0.0124 | 0.0168 | 0.0134 | 0.0126 | 0.0130 | 0.0109 | 0.0081 |
| ours, 2.7 GB | **0.0047** | 0.0068 | **0.0052** | **0.0046** | **0.0052** | **0.0040** | **0.0025** |
| Xylolabs Q4_K_M, 2.7 GB | 0.0051 | **0.0058** | 0.0060 | 0.0054 | 0.0057 | 0.0047 | 0.0028 |
| our 2.7 GB plan, ordinary rounding | 0.0062 | 0.0084 | 0.0067 | 0.0062 | 0.0066 | 0.0057 | 0.0037 |
| ours, 3.0 GB | **0.00216** | 0.0031 | **0.0024** | **0.0021** | **0.0023** | **0.0019** | **0.0012** |
| Xylolabs Q5_K_M, 3.0 GB | 0.00221 | **0.0025** | 0.0026 | 0.0024 | 0.0024 | 0.0020 | 0.0013 |
| our 3.0 GB plan, ordinary rounding | 0.0029 | 0.0040 | 0.0031 | 0.0029 | 0.0029 | 0.0026 | 0.0019 |

- **Rounding did the work.** It took 24 to 25% off each plan's error. With ordinary rounding, all three plans were behind Xylolabs' finished files.
- **Wikipedia text is a loss at 2.7 and 3.0 GB**, by 17 and 26%. The page says so.
- **Seven other makers:** none of their 14 files near these sizes was closer than ours on any of the six texts. The closest had 16% more error on average.
- **Speed** on one A40: 105, 99 and 100% of Xylolabs' files.
- We have not tested real tasks, long chats, home cards or other loop counts.

### Smaller, from the same tests

The same 12,632 tests also made plans for five smaller sizes that day. Two things changed. Types our rounding can't improve cost a third more, and at each size we also tried a plan where Wikipedia counts twice. The candidates were read whole on the picking text, and the best one at each size was kept: Wikipedia twice at 1.5, 1.8 and 2.1 GB, every text once at 1.3 and 1.6 GB. We wrote a limit down before that reading. With ordinary rounding, a plan may have at most 1.25 times the error of Xylolabs' finished file, or must beat llama.cpp's own mix where Xylolabs have no file.

| file | average KLD | Wikipedia | code | medicine | science | math | tool calls |
|---|---|---|---|---|---|---|---|
| ours, 2.1 GB | **0.0223** | 0.0328 | **0.0248** | **0.0224** | **0.0234** | **0.0184** | **0.0122** |
| Xylolabs IQ3_M, 2.1 GB | 0.0263 | **0.0312** | 0.0305 | 0.0277 | 0.0288 | 0.0240 | 0.0157 |
| our 2.1 GB plan, ordinary rounding | 0.0317 | 0.0438 | 0.0337 | 0.0332 | 0.0329 | 0.0281 | 0.0184 |
| ours, 1.8 GB | **0.0420** | 0.0622 | **0.0456** | **0.0413** | **0.0437** | **0.0355** | **0.0237** |
| Xylolabs IQ3_XXS, 1.8 GB | 0.0493 | **0.0577** | 0.0564 | 0.0540 | 0.0556 | 0.0449 | 0.0274 |
| our 1.8 GB plan, ordinary rounding | 0.0582 | 0.0819 | 0.0616 | 0.0613 | 0.0595 | 0.0502 | 0.0349 |
| ours, 1.6 GB | **0.0724** | **0.1065** | **0.0777** | **0.0718** | **0.0797** | **0.0584** | **0.0401** |
| llama.cpp's own IQ3_XXS mix, 1.7 GB | 0.1127 | 0.1550 | 0.1215 | 0.1159 | 0.1196 | 0.0948 | 0.0695 |
| our 1.6 GB plan, ordinary rounding | 0.0884 | 0.1260 | 0.0903 | 0.0913 | 0.0960 | 0.0734 | 0.0535 |
| ours, 1.5 GB | **0.1035** | **0.1522** | **0.1089** | **0.1057** | **0.1134** | **0.0839** | **0.0568** |
| llama.cpp's own IQ2_S mix, 1.5 GB | 0.3270 | 0.4439 | 0.3319 | 0.3618 | 0.3521 | 0.2810 | 0.1910 |
| our 1.5 GB plan, ordinary rounding | 0.1267 | 0.1759 | 0.1316 | 0.1336 | 0.1369 | 0.1041 | 0.0779 |
| ours, 1.3 GB, not published | **0.2572** | **0.3913** | **0.2679** | **0.2634** | **0.2740** | **0.2036** | **0.1429** |
| llama.cpp's own IQ2_XXS mix, 1.3 GB | 0.5515 | 0.7373 | 0.5864 | 0.5880 | 0.5976 | 0.4808 | 0.3189 |
| our 1.3 GB plan, ordinary rounding | 0.2830 | 0.3967 | 0.2883 | 0.3011 | 0.3027 | 0.2392 | 0.1698 |

- **Xylolabs' files of the same size:** ours has 15% less error at 2.1 and at 1.8 GB, and 5% and 8% more on Wikipedia. The page says so.
- **The plan and the rounding do different work.** With ordinary rounding on both sides, our plans had 4% (2.1 GB) and 9% (1.8 GB) less error than Xylolabs' types. Their finished files were still ahead of our plans until ours were rounded too. Their rounding takes 31 to 34% off on Wikipedia, ours took 24 to 25% there and 26 to 35% on the other texts.
- **Our rounding gives less at the smallest sizes:** 28 to 30% off at 1.8 and 2.1 GB, 19% at 1.5 and 1.6 GB, 10% at 1.3 GB.
- **1.3 GB broke down.** It has less than half the error of llama.cpp's own mix of that size, and still repeated itself in 5 of 40 long answers and got 2 of 12 short questions wrong. The other four never got stuck, had all 12 right, and lost at most one of 48 tool calls against the full model. So it isn't published, and a low error next to a rival doesn't show that a file works.
- **Five other makers:** none of their 11 files between 1.7 and 2.2 GB was closer than ours of about the same size on any text. They had 1.9 to 5.5 times the error on average. A twelfth file, alder-ai's PV2, uses a type our engine can't read.

The tests, plans and scores, and a script that makes the seven published plans again: [`runs/dory2`](../runs/dory2).

## 55. From one pasted line, on a rented card

*26 December 2026.* Can somebody without our tools or our computers run the whole method? We rented one RTX 4090 on RunPod, pasted the line from the [README](../README.md#can-i-make-my-own) and named nothing but the model, Qwen3 0.6B, and a time limit.
The program picked 4 bits, found other makers' files of that size, tested all 197 parts alone at 24 types on seven kinds of text, planned, checked the plan, rounded and tested the file. KL divergence from the full model on 65,536 tokens of each text, the second half of every piece scored, inside the model's own chat turn. Lower is closer.
No price, plan or rounding was made on these pieces, but the check before the rounding read the same ones, as pass or fail.

| Text | Ours, with our rounding | Ours, ordinary rounding | llama.cpp's own planner | Unsloth IQ4_XS | llama.cpp's stock IQ4_XS |
|---|---|---|---|---|---|
| Wikipedia | **0.0358** | 0.0485 | 0.0629 | 0.0870 | 0.0883 |
| code | **0.0237** | 0.0330 | 0.0467 | 0.0663 | 0.0665 |
| medicine | **0.0269** | 0.0387 | 0.0505 | 0.0716 | 0.0717 |
| science and engineering | **0.0272** | 0.0380 | 0.0511 | 0.0737 | 0.0740 |
| math | **0.0175** | 0.0254 | 0.0356 | 0.0533 | 0.0514 |
| tool calls | **0.0082** | 0.0124 | 0.0213 | 0.0299 | 0.0304 |
| long chats | **0.0196** | 0.0296 | 0.0502 | 0.0677 | 0.0707 |

- **It won on all seven texts:** 52% less drift than llama.cpp's planner's file and 66% less than Unsloth's, every text counting the same. All files are 368 MB, and all write at about 800 tokens a second on that card.
- **The plan alone, without our rounding, was 31% ahead of llama.cpp's planner.** The rounding is the rest. That planner's file has ordinary rounding.
- **One rival, not three.** The program also picked files from openwalrus and Jeney. They are copies of Unsloth's file, to the byte. The report still lists all three; the program now counts such copies once.
- **The parts added up:** the plan's whole model came out at 1.00 times the sum of its parts, and between 0.91 and 1.08 on single texts.
- **It took four tries.** The first died on one dropped download. In the second llama.cpp's 16-bit arithmetic on the card blurred the small tests, so the fast reader was turned down and the run stopped at its time limit. The third tested every part and then filled its volume with temporary files. The fourth took up the third's saved tests on a new pod and finished. All three faults are fixed.
- **Time and cost.** The steps took 2.6 hours together: 1.5 for the part tests, half an hour for the check of the plan, 17 minutes for the rounding. With setting up and the wait at the end, a run from scratch should take about 3 hours, about $2.75 at $0.89 an hour. That is an estimate, because no single run went from start to end.
- **The pod switched itself off** at the end.
- **What it doesn't show.** One small model at one size, on one kind of card. This is closeness, not jobs.
- Tests, prices, plan and report: [`runs/qwen06-one-line`](../runs/qwen06-one-line).

## 56. A second round of tests, from inside the plan

*27 December 2026.* Four new papers had ideas that might make plans better. We tried each for free, on scores we already had or on our own processor, and judged every plan on text that it had never seen. One idea is now in the program.

**What won.** Benazir and others ([MoE-XBench](https://arxiv.org/abs/2608.21693)) report that compression steps which look fine alone can do harm together. Our prices come from parts tested alone. So we took a finished plan, squeezed the whole model by it, and tested parts again from there, one moved up to two sizes up or down, wherever another size had nearly won.
What the second round says differently goes into the price by half. Then the plan is made again. In the table below it went in only as far as the pieces of text agreed on it; since 29 December that rule is gone ([why](#the-programs-own-second-round)).

| Model | Bits a weight | Drift with the second round, against without | Range |
|---|---|---|---|
| Qwen3 0.6B | 2.80, from inside our own plan | **9.6% less** | 8.2 to 11.0% less |
| Qwen3 0.6B | 2.80, from inside RCO's plan | **7.0% less** | 5.7 to 8.2% less |
| Qwen3 0.6B | 3.70, from inside RCO's plan | level | 1.3% less to 1.4% more |
| Qwen3 0.6B | 5.36, from inside RCO's plan | 0.2% less | 0.7% less to 0.3% more |
| Granite 1B, experts only | 2.06, from inside our own plan | **7.7% less** | 6.1 to 9.2% less |
| Granite 1B, experts only | 2.50, from inside our own plan | level | 1.7% less to 0.1% more |
| Granite 1B, experts only | 2.06, from inside a plain file | **4.2% less** | 2.6 to 5.9% less |
| Granite 1B, experts only | 2.50, from inside a plain file | 2.0% more | 0.5 to 3.7% more |
| Granite 1B, experts only | 3.06 and 3.60, from inside a plain file | the same plan | |

Qwen3 was scored on 72 pieces of six kinds of text, Granite on 32. The range is the middle 95% of 1,000 redraws of the pieces: it covers the luck of the text, not that of having tried two small models. [RCO](https://github.com/IST-DASLab/RCO) (Helcig and Alistarh) is another planner; its plans of these sizes were at hand, with such tests made around them.

- **It pays under 3 bits only.** Above that, the two rounds say nearly the same, and going by all of the difference made plans up to 4.2% worse. So the program does it only for plans under 3 bits a weight.
- **The whole model has the last word.** As before, every plan is read as a whole model and the best is taken. On Granite, with the tests from inside plain files, that turns the second plan down at 2.50 bits (it came out 4.7% worse there too) and takes it at 2.06 (8.4% better there).
- **On text no version of the rule had been scored on**, 42 of the 72 pieces, the gain on Qwen3 at 2.80 bits was 10.9% (9.4 to 12.4), and all six kinds of text gained. On the other 30 it was 8.0%, with math level.
- **It has to be our own plan.** The first Granite tests were those of [study 52](#52-prices-from-a-squeezed-model-and-from-whole-files), made inside plain files with every expert at one type. Made inside our own plan, as the program does it, 305 tests gave more at 2.06 bits, and the harm at 2.50 was gone. Read as whole models on the pricing text, the second plan is 8.8% better at 2.06 bits, so it is taken, and 0.4% worse at 2.50, so the first plan stays.
- **The noise rule looked too careful.** On Granite, half of the difference whatever the noise did better still from inside our own plan: 10.4% less at 2.06 bits and 2.6% less at 2.50. From inside plain files it did worse. We saw that afterwards, on one model with eight pieces of text to go by, so the rule stayed until a test we wrote down first said otherwise.
- **These plans come from test scripts** with the same rule, 13 types and six kinds of text. The program tests 24 types on seven.

#### The program's own second round

*29 December 2026.* Then the program did it by itself on Qwen3 0.6B, with all its types and texts. It picked 720 and 729 tests, close calls inside its own plans at 2.82 and 2.31 bits, and a home graphics card (RTX 5070 Ti) read them in 39 minutes. The rule for the noise was written down before anyone saw a score: it goes if plans without it drift less at both sizes, clearly so at one.

| Bits a weight | Plan after the second round, against | Change | Range |
|---|---|---|---|
| 2.82 | the plan before it | **4.4% less** | 3.0 to 5.8% less |
| 2.31 | the plan before it | **13.1% less** | 11.9 to 14.4% less |
| 2.82 | the second plan with the noise rule | 0.6% less | 1.5% less to 0.2% more |
| 2.31 | the second plan with the noise rule | 1.1% less | 0.2 to 2.0% less |
| 2.82 | llama.cpp's own planner | **44.1% less** | 43.1 to 45.1% less |
| 2.31 | llama.cpp's own planner | **56.4% less** | 55.6 to 57.3% less |

- **It gains more the harder the squeeze.** Inside the plan a change costs 1.45 times as much as in the full model at 2.82 bits, and 2.44 times at 2.31.
- **The noise rule is gone.** That is worth about 1%, and one thing less to go wrong. Above 3 bits it did help (4.2% on Granite at 3.06 bits), but there is no second round there.
- **At 2.82 bits it gained less than our test script did at 2.80**, 4.4% against 9.6%. The program's first plan already drifted less, so there was less to win.
- **Every kind of text gained** at both sizes, but for math at 2.82 bits, which stayed level.
- **The program took both.** Read as whole models on the pricing text, the second plans were ahead on all seven texts, 7% less drift at 2.82 bits and 13% at 2.31, so it picked them over its first ones. (That run still had the noise rule at 2.82 bits. For this test it was also told to go on where its first check would have stopped it, see below.)
[Scored on 72 pieces of six kinds of text no price had seen; not rounded yet. One small model, two sizes.]

#### The check that stopped small files

When we ran the program itself on Qwen3 0.6B, it never got to the second round. Its check on whole layouts stopped it at 2.31 and at 2.82 bits, before any plan. That check asks if the parts add up on four layouts, and one of them is 30% smaller than the wanted file. At 2.82 bits the layouts came out 0.68 to 1.41 times their forecast, two of them in the wrong order. At 2.31 bits the first half of the layers cost up to 2.43 times
more than priced, and the four files drifted 2.5 to 11.

So we wrote down first what would show that the stop is wrong: a plan that beats llama.cpp's own planner and the file to beat, on text no price had seen. Then we lifted it for this test and let the program make its plan. The table shows the plan before the second round.

| Bits a weight | Our plan's drift against | Change | Range |
|---|---|---|---|
| 2.82 | llama.cpp's own planner | **41.6% less** | 40.3 to 42.7% less |
| 2.82 | every part at about the same size (a 1% larger file) | **18.6% less** | 17.0 to 20.4% less |
| 2.82 | llama.cpp's stock IQ1_M | **87.9% less** | 87.4 to 88.4% less |
| 2.31 | llama.cpp's own planner | **49.8% less** | 48.7 to 50.8% less |
| 2.31 | every part at about the same size | **32.8% less** | 31.6 to 34.0% less |

Our plan drifted less on all six kinds of text at both sizes. The sums were wrong about how much whole files drift, and right about which file is better: at 2.82 bits they put the four files above in the order in which they came out. All of these files are badly worn (ours at 2.31 bits still drifts 1.65 on average): the
plan wins, which doesn't make the file a good one. So under 3 bits the program now goes on where the parts don't add up, and takes a plan only if its whole model beats every file of its size. Above 3 bits nothing changed.
[Scored on 72 pieces of six kinds of text; these files are not rounded yet.]

**What lost, and is not in the program.**

- **The worst-hurt text first** ([MESA](https://arxiv.org/abs/2609.04453)). The text that loses most gets more weight, again and again. On Dory2 4B, with plans made from half of the pieces and judged on the other half, that gave 2 to 5% more drift on average at all six sizes, and mostly made the worst text worse too. What the planner already did, more weight for a text where it leads its closest
  rival least, held up on the unseen half: 0.5 to 1.3% less drift at three sizes and no change at two.
- **Steadier prices.** Weighing texts by how steady their scores are, or pulling the texts' prices together (an idea near [PARSER](https://arxiv.org/abs/2609.00575), which scores experts by what they do to the layer's output), gave about 1% on Dory2 with half of the text, and 0 to 0.3% with all of it.
- **Training after the squeeze** ([2609.06076](https://arxiv.org/abs/2609.06076)) is not a planner's step. We have not tried it.

**What leaving out a kind of text costs.** On Qwen3 0.6B a plan whose prices never saw a kind of text is foretold to drift 1 to 3% more on it, and one priced on Wikipedia and code alone 2 to 4% more on tool calls and long chats. So all seven stay.

Two small models. On a large one this is unproven in our lab, as we have yet to test. The scores and plans: [`runs/plan-method`](../runs/plan-method).

## 57. Planning from a squeezed start

*28 December 2026.* Every test so far squeezed one part of the full model, so the full model had to fit in the computer. A 35B model doesn't fit in ours. Can the tests start from a file that is squeezed already, say to 5 bits? One part is squeezed further, the rest of the model stays as it is in that file, and the score is against that file, not against
the full model. We wrote down what would count as good enough before any score.

Change in drift of the finished file, against the plan made from the full weights at the same bits a weight. Lower is better. All files here were made from the full weights, with llama.cpp's ordinary rounding.

| Start for the tests | Qwen3 0.6B, 2.5 bits | 3.06 bits | 3.7 bits | Granite 1B, 2.5 bits | 3.06 bits | 3.7 bits | Average |
|---|---|---|---|---|---|---|---|
| Full weights: the drift itself | 1.263 | 0.561 | 0.217 | 0.453 | 0.209 | 0.075 | |
| Q8_0 | +0.3% | -0.1% | -0.7% | -0.5% | +1.7% | -0.3% | +0.1% |
| Q6_K | +2.7% | -1.8% | +0.1% | -0.4% | -0.6% | -1.1% | -0.2% |
| Q5_K_M | -2.2% | +0.3% | +1.0% | -0.2% | +1.0% | -1.3% | -0.2% |
| MXFP4, small parts at Q8_0 | +1.9% | +3.0% | -1.4% | +0.9% | -0.4% | +1.9% | +1.0% |
| MXFP4, every matrix | +1.5% | -2.4% | +0.1% | | | | |
| *Full weights, priced on other pages* | +2.5% | -0.8% | -1.0% | +0.9% | -2.2% | -0.8% | -0.2% |
| *No tests* | +38% | +1.5% | +17% | +18% | +9% | +14% | |

Each file was read on 72 pieces of six kinds of text that no price had seen. The middle 95% of 4,000 redraws of the pieces is 1 to 2 points either side of most numbers. The second row from the bottom shows what the luck of the pages does to a plan from the full weights: as much as most squeezed starts do. "No tests" gives
the matrices one size that fits, on Granite with the small parts at Q5_K.

- **Plan from Q5 or better.** The three K and Q8 starts can't be told apart, or from the full weights, so the smallest will do. MXFP4 works too, less steadily: one of its plans was clearly worse, Qwen3 at 3.06 bits.
- **Make the file from the full weights all the same.** The 3.06-bit plans, made from the start file itself, drift 1 to 5% more from Q6 and Q5 and 32 to 51% more from MXFP4. Making a file reads the full weights a piece at a time, so they don't have to fit.
- **A start can't say what a size as fine as its own costs.** Moving a Q5 part to Q8 changes next to nothing, though Q5 isn't free. So the scores of such sizes are not used: they are the last coarser size's score, times how much finer the size rounds random numbers. All numbers above are made that way. Taking the scores as measured came
  out up to 3 points worse and up to 1 better, inside the noise.

**In the program** since then: `part_sweep.py arms --squeezed-start`, with the squeezed file as `--ref`. Every part is still tested at every size. The start stays in its file on the drive, and the system keeps in memory what fits. A tested part gets a place of its own in the tested type itself, so the engine multiplies it as it would in a finished file. On a
tiny model with experts, all parts put in place that way score exactly what the finished file of the same types scores in the same reader, and within 1% of what `llama-perplexity` finds for it. On a software graphics card (llvmpipe, through Vulkan) the two match each other as well, also when the whole model stays in main memory and only the multiplying is done on the card.

The two readers against each other, on 54 tests of Granite from its Q5_K_M file with the experts' picks held: the program's scores and those of the script behind the table are within 7% of each other on 52, most within 3%, and in the same order. On the other two, moves to Q5_K and Q8_0, both say next to nothing (0.000002).

**The engine's own rounding gets in the way.** Those 54 were read in 32-bit arithmetic. From the real Q5 file on a processor, every test came out about 0.006 higher, because the engine rounds what it multiplies a squeezed weight with to 8 bits, and any change at all makes that fall differently in every layer behind it. That is more than most of the parts we tested cost at 4 bits. NVIDIA
cards do the same through CUDA, going by llama.cpp's source, but round smaller groups. A part's own test at its finest size shows this error and nothing else, so the program now takes it off that part's other scores:

| 13 tests of layer 7 and the word embeddings | Score against exact arithmetic, middle | Middle 80% |
|---|---|---|
| From the Q5 file, on a processor | 5.0 times | 2.0 to 24 times |
| The same, less the part's score at its finest size | 1.3 times | 1.2 to 2.1 times |
| Every other part in 32 bits, only the tested one in its own type | 1.01 times | 1.00 to 1.09 times |

The smallest scores stay the least sure. Through Vulkan the engine can multiply without that rounding, and the program switches it off there. What stayed was rounding to 16 bits: on a tiny copy of Dory2 on a software card it left about 0.0007 under every score. The program has Vulkan use 32 bits now, and there the error is 0.00002 or less. A real card, an RTX 3060, still added about 0.0004: its cooperative matrices add up in 16 bits whatever that switch says. The program switches those off as well now. On that card, one matrix of Dory2 moved from Q5_K to Q8_0 then scored 0.000002, as much as its rounding error says, and four other tests came out within 10% of the same tests on a processor.

**With the experts' picks held.** The tests behind the first table let the model pick its experts afresh, and the program holds the start's picks. So Granite from Q5_K_M was priced and planned once more that way, all 274 tests. Against the same plans from the full weights its files drift 0.6% less at 2.5 bits (3.0% less to 1.8% more), 5.0% less at 3.06 (7.0 to 2.9% less) and 1.7% less at 3.7 (4.0% less to 0.7% more). So this is level too, or a little better. We haven't priced the full weights with held picks on these pages, so we can't say yet if the holding is what helped.

**What this doesn't show.** Two small models, and a shorter recipe than the program's: two layers tested at 8 sizes, the others at one. Our own rounding was left out, and this is drift, not jobs. Nothing above 3.7 bits was tried. A large model, and a real graphics card, are unproven in our lab, as we have yet to test. `make` doesn't offer the squeezed start yet; the
script does. Scores and plans: [`runs/plan-method`](../runs/plan-method), the `squeezed-start-` files.

## 58. Dory2.0 planned at home

*28 to 29 December 2026.* [Study 53](#53-dory20-every-part-tested-at-every-size) planned Dory2.0 4B from 12,632 tests on a rented card, for about $24. How close does an evening on a laptop come? The laptop's card has 6 GB and can't hold the full weights, so the tests started from another maker's Q5_K_M file
([study 57](#57-planning-from-a-squeezed-start)). Not from ours, whose layout came out of the paid tests. How the plans would be made and judged was written down before any score.

- **The tests:** 1,032 on an RTX 3060 under Windows, through Vulkan, in 3.2 hours. 240 matrices alone, and the 228 small ones around the loop in 18 groups, each at IQ3_XXS, Q2_K, Q4_K and Q8_0. Six pieces of 384 words, one a kind of text. The paid test had up to 27 types a matrix and six pieces a kind.
- **The other types** lie on a line between the tested ones, by how much each rounds the matrix. Types as fine as Q5 follow the rule of study 57. The same picker then spent the same bytes.
- **The judging:** every plan made from the full weights with llama.cpp's ordinary rounding, on 24 fresh pieces of 1,024 words, four a kind.

Drift against the plan from the paid test, at the same bytes. Lower is better. The range is the middle 95% of 4,000 redraws of the pieces.

| Size | Paid test: the drift itself | At home, from the Q5 file | The same 1,032 tests from the full weights | No tests: rounding error times size |
|---|---|---|---|---|
| 1.53 GB | 0.132 | +39% (34 to 45) | | +195% |
| 1.65 GB | 0.094 | +24% (21 to 27) | | +231% |
| 1.83 GB | 0.061 | +16% (10 to 24) | +11% (6 to 16) | +289% |
| 2.05 GB | 0.033 | +21% (17 to 25) | +14% (10 to 18) | +395% |
| 2.40 GB | 0.013 | +20% (16 to 24) | +16% (12 to 21) | +801% |
| 2.69 GB | 0.007 | +8% (4 to 11) | | +1,358% |

- **Not as good as the paid plans.** We had set 3% as the limit for that, and no size reaches it. Going by rounding error alone is far worse, so the evening of tests does most of the work.
- **Most of the gap is the short recipe,** two thirds to four fifths of it. The fourth column is the paid test's own scores, cut down to the same matrices, types and pieces of text (its tool-call piece was twice as long). The Q5 start costs the rest. On the two small models of study 57 it cost nothing.
- **Against other makers' files,** by way of study 53's scores on other pages: at 1.8, 2.05 and 2.4 GB the home plans would drift less than every file of that size we scored there but Xylolabs' and our own. That is a calculation, not a reading.
- **16-bit arithmetic spoils such tests.** On the first try the card added up in 16 bits, which put 0.0003 to 0.0007 under every score. Half of the tests at IQ3_XXS cost less than that. In 32 bits, a matrix moved from Q5_K to Q8_0 scores 0.000002, as its rounding error says it should. The paid test ran in 16 bits too. Going by its
  Q8_0 tests that put about 0.00005 under its scores, and its plans take that off.

**What this doesn't show.** One model without experts, one card, ordinary rounding, drift and not jobs. The tests ran on a laptop with other programs open. A second round of tests from inside the plan ([study 56](#56-a-second-round-of-tests-from-inside-the-plan)) might close part of the gap: unproven in our lab, as we have yet to test. Tests, plans and scores: [`runs/plan-method`](../runs/plan-method), the `squeezed-start-dory2` files.

## Tried, with no result

These support no claim either way: a first same-size test against a GSQ-RCO file of Qwen 4, which reached its cost limit before any file was scored (study 19 is the second); a ladder of
trellis sizes on Qwen3.5 4B, which ran out of card memory; and the full trellis runs on Qwen 4 and Cascade 3, which we stopped when we moved to
plain GGUF.
