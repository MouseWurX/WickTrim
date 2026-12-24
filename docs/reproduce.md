# Check our results

Two ways, and a record of a third. As far as we know nobody outside has done any of them yet. If you do, open an issue with what you
got, whether it agrees or not.

| | Shows | Needs | Time |
|---|---|---|---|
| [1. Rebuild the plans](#1-rebuild-the-plans) | our published files hold the plan this code makes from the published prices | any computer | seconds |
| [2. Run the whole method on a small model](#2-the-whole-method-on-a-small-model) | every step works, start to finish, with nothing private | a computer with a C++ compiler, better one with a graphics card | many hours on a processor |
| [3. A full-size file, made twice](#3-a-full-size-file-made-twice) | what we got when we made one again | nothing: a record | |

## 1. Rebuild the plans

```bash
git clone https://github.com/MouseWurX/WickTrim && cd WickTrim
pip install numpy
python tools/rebuild_plans.py --online
```

It takes the price tables in [`runs/prices/`](../runs/prices), does the arithmetic those files were planned with, and compares the result with the types in
the headers of the files on Hugging Face (it downloads only the headers, a few megabytes each). You should see:

```
Qwen4-35B-A3B-WICK-3-R-IQ3_XXS.gguf: 0 of 340 planned weights differ (budget 12,999,475,200 bytes)
Qwen4-35B-A3B-WICK-4-R-IQ4_XS.gguf: 0 of 340 planned weights differ (budget 17,978,818,560 bytes)
Qwen4-35B-A3B-WICK-4-R-Q4_K_M.gguf: 0 of 340 planned weights differ (budget 20,391,739,392 bytes)
Qwen4-35B-A3B-WICK-5-R-Q5_K_M.gguf: 0 of 340 planned weights differ (budget 23,875,371,008 bytes)
Muse-Glimmer-1.5-30B-WICK-3-R-IQ3_XXS.gguf: 0 of 416 planned weights differ (budget 9,621,221,376 bytes)
Muse-Glimmer-1.5-30B-WICK-4-R-IQ4_XS.gguf: 0 of 416 planned weights differ (budget 13,382,074,368 bytes)
Muse-Glimmer-1.5-30B-WICK-4-R-Q4_K_M.gguf: 0 of 416 planned weights differ (budget 15,056,910,336 bytes)
Muse-Glimmer-1.5-30B-WICK-5-R-Q5_K_M.gguf: 0 of 416 planned weights differ (budget 17,764,890,624 bytes)
Nemotron-Labs-Cascade-3-30B-A3B-WICK-M-MXFP4.gguf: 0 of 46 planned weights differ (budget 15,605,366,784 bytes)
NemoChonk-Nano-95B-A7B-Preview-WICK-2-R-IQ2_XXS.gguf: 0 of 56 planned weights differ (budget 24,360,517,632 bytes)
Muse-Glimmer-1.5-30B-WICK-3-RT-IQ3_XXS.gguf: 0 of 416 planned weights differ (budget 9,799,831,808 bytes)
Muse-Glimmer-1.5-30B-WICK-10.7GB-IQ2_XXS.gguf: 0 of 416 planned weights differ (budget 9,499,077,664 bytes)
Muse-Glimmer-1.5-30B-WICK-11.5GB-IQ3_XXS.gguf: 0 of 416 planned weights differ (budget 10,326,657,056 bytes)
Muse-Glimmer-1.5-30B-WICK-14.1GB-R-Q3_K_M.gguf: 0 of 416 planned weights differ (budget 12,400,219,104 bytes)
NemoChonk-Nano-95B-A7B-Preview-WICK-34GB-R-IQ2_M.gguf: 0 of 56 planned weights differ (budget 34,000,000,000 bytes for the whole file)
NemoChonk-Nano-95B-A7B-Preview-WICK-46GB-R-IQ3_M.gguf: 0 of 56 planned weights differ (budget 46,000,000,000 bytes for the whole file)
Nemotron-Labs-Cascade-3-30B-A3B-WICK-15GB-R-MXFP4.gguf: 0 of 46 planned weights differ (budget 15,206,000,000 bytes)
Nemotron-Labs-Cascade-3-30B-A3B-WICK-16GB-R-MXFP4.gguf: 0 of 46 planned weights differ (budget 16,006,000,000 bytes)
Nemotron-Labs-Cascade-3-30B-A3B-WICK-17GB-R-MXFP4.gguf: 0 of 46 planned weights differ (budget 17,006,000,000 bytes)
```

The 14.31 GB Cascade file is missing because one input of its plan, how much the rounding helped each weight, was not kept. With the average
in its place, 2 of its 46 weights come out differently. The last three files are put together from pieces of the 14.31, 17.98 and 18.90 GB ones. Their plan
([`casplan.py`](../runs/cascade-sizes/casplan.py)) also starts from those files' measured scores and from the 14.31 GB file's types, and its budget is for the whole file.

WICK-3-R and WICK-3-RT are earlier 11.50 GB Glimmer files that have since been replaced. The script reads their headers from the page's history, so it still works. The 10.67 and 11.50 GB files were replaced once under the same names. Their types didn't change, so they rebuild from the same plans. The plans of WICK-3-RT and the 10.67, 11.50 and 14.10 GB files
([`glimplan.py`](../runs/glimmer-tuned/glimplan.py)) also start from the scores of [study 39](studies.md#39-what-glimmers-parts-really-cost), where twelve groups of matrices were squeezed one at a time.

Two NemoChonk files are not in the list because they have no plan of their own. The 27.32 GB file has the experts of the 29.83 GB one, with everything else at one of three mixes we tried
([`nemosmall.py`](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/nemochonk-sizes/nemosmall.py)). The 39.99 GB file has every expert at IQ3_XXS. The 33.99 and 45.92 GB plans are made by [`plan.py`](../runs/nemochonk-sizes/plan.py), which also
reads the 29.83 GB file's types and the scores of three layers with only half of their experts squeezed.

The four in-between Qwen 4 files (24.08, 25.09, 27.24 and 29.40 GB) have a script of their own, because their planner favoured matrices that were already
rounded in our other files:

```bash
python runs/qwen4-in-between/plan.py
```

It gives the 24, 25 and 27 GB plans exactly. At 29 GB one small matrix of 340 comes out as Q5_K where the file has Q6_K, and we have not found out why. The published files match the type lists in
[`runs/qwen4-in-between/plans`](../runs/qwen4-in-between/plans).

## 2. The whole method on a small model

Follow the [quick start](../README.md#can-i-make-my-own). It tests every part of the model alone at every size, about 2,400 tests for Qwen3 0.6B, so expect
many hours on a processor. We have not run the program from start to finish since it does that.

Before, with calculated prices, a quick run of Qwen3 0.6B at 3 bits on a 4-core processor gave this:

| File, 0.35 GB each | KL divergence, wikitext-2 | KL divergence, source code |
|---|---|---|
| WickTrim | 0.270 | 0.195 |
| llama.cpp's planner | 0.469 | 0.360 |
| llama.cpp IQ3_XXS | 0.801 | 0.629 |

That report said "slower": on our processor the WickTrim file wrote at about 80% of the speed of the planner's file, and as fast as the IQ3_XXS one
([study 36](studies.md#36-the-program-with-the-stop-check)).

That was with llama.cpp `de66854b`. Another version, processor or thread count can move the numbers a little.
This run reads public text only: wikitext-2, and source code from public projects pinned in [`text.py`](../src/wicktrim/text.py).

## 3. A full-size file, made twice

The 17.98 GB file of Nemotron-Labs Cascade 3 30B-A3B has one type for every expert, and our rounding. [The script that made it again](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/repeat-cascade-18gb.sh)
is in this repository's history and no longer in the repository, because it rounds a file without testing every part first. Its results stay:

| | KLD, wikitext-2 | KLD, source code | Bytes |
|---|---|---|---|
| ours | 0.0526 ± 0.0008 | 0.0243 ± 0.0009 | 17,980,128,864 |
| llama.cpp, same types | 0.0747 ± 0.0009 | 0.0282 ± 0.0011 | 17,980,128,864 |

**Repeated by us, at full size, on 23 December 2026.** That script ran from start to finish on another rented card, one A100 80 GB (PCIe), in 65 minutes for $2.27. Both files got the
same scores as in our first run, in every digit the test prints ([wikitext-2](../runs/scores/cascade-18gb-repeat-wiki.tsv), [code](../runs/scores/cascade-18gb-repeat-code.tsv); code at commit
[`2faa0c90`](https://github.com/MouseWurX/WickTrim/commit/2faa0c908813e12d68d799241502f5342a2048de)). The steps took:

| Step | Minutes |
|---|---|
| building the engine | 5.7 |
| downloading the model | 1 |
| writing the full model as a GGUF | 1 |
| the importance matrix, and llama.cpp's file | 4.6 |
| what goes into each expert | 7.2 |
| rounding | 35.4 |
| scoring both files on both texts | about 9 |

It was our third try. The first stopped early, because cmake was missing. The second ran into our own time limit, because writing the full model took 27 minutes on that computer.

**Not the same file, byte for byte.** Ours came out 32 bytes longer than the published one, llama.cpp's file did too, and the checksums differ. The header of a GGUF holds names taken from the
folders it was made in, and those were different. We did not compare the weights themselves. Graphics cards can add in a different order
from run to run, so expect scores that agree within the error.

It is a test of the rounding. There is no plan in this file, since every expert has the same type.

To score a published file without making it, use `wicktrim compare`, or [`kld_check.sh`](../src/wicktrim/scripts/kld_check.sh) with `KLD_CHUNKS=32 KLD_CTX=2048`
against a BF16 file you converted from the original weights.

## What you can't repeat, and why

- **The prices of the four large models.** They come from text that is partly private: our own tuning jobs, answered by the model itself. The jobs are 52
  questions from a tuning split of a private test set, Bob's mail, office and repository exercises, and requests the model wrote for itself, mixed with
  public tasks from [UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal) and wikitext-2. We keep the jobs private so that the test set they belong to stays useful. You can make
  prices of your own with `wicktrim make --prompts`, but they will not equal ours.
- **What that means for scores.** None of the 163 questions we judge finished models on was used for the prices, but some tuning questions are of
  the same kind with other numbers. The KL divergences here are measured on wikitext-2's test part and on the source code of our engine. The prices
  and the rounding never read either.
- **The Glimmer plans did lean on the Wikipedia test text.** Their prices were put on the scale of six single layers, and those were scored on wikitext-2's test part
  ([script](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-layer-check/glimprobe.sh)). On fresh text our first 3-bit file did fall further behind the
  best rival ([study 34](studies.md#34-two-files-on-fresh-text)). The plans of the 10.67, 11.50 and 14.10 GB files used total scores on both the Wikipedia test text and the code text, so go by their fresh scores. We also chose between versions of those three by the fresh scores, and how far to stretch the first two ([study 48](studies.md#48-glimmer-with-our-rounding-and-half-the-stretch)). NemoChonk's prices were put on the scale of eight layers scored on the Wikipedia test text and on the code text, so go by its fresh scores.
- **Cascade's layer check used another part.** Its single layers were scored on wikitext-2's validation part ([script](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/cascade-14gb/casround.sh)), which shares no
  paragraph with the test part. The 14.31 GB plan used nothing from the test part. The three mixed files (15.19, 16.00 and 17.00 GB) used four numbers from it, the finished files'
  own scores, to weigh one type against another ([`casplan.py`](../runs/cascade-sizes/casplan.py)). With those files' code scores in their place, the 15.19 GB plan comes out the same, and 9 and 18 of
  the 46 weights change in the other two.
- **The Qwen 4 prices were measured on another version.** They come from Qwen 4 35B-A3B Uncensored. The plans were then used on Qwen's own
  weights. Its joining matrices were raised to 8 bits or more afterwards, outside the plan.
- **Half of the rounding text is our own source code.** The rounding read 24 pieces of wikitext-2's train part and 24 of [Bob](https://github.com/MouseWurX/Bob)'s source, fetched at a fixed
  commit. It is public, but it is not neutral: a model that sees a lot of code may gain more from it.
  The 14.10 GB Glimmer file and the replaced WICK-3-RT read a third text as well, C and C++ from curl and fmt ([`text3.py`](../runs/glimmer-tuned/text3.py)). The rounding of the 10.67 and 11.50 GB files read another text, 328,000 tokens of wikitext-2's train part and code in 14 languages. Their importance matrix read 393,000 tokens: wikitext-2's train part, Bob's source and
  code in 14 languages ([sources of both](../runs/glimmer-why/SOURCES.txt)). WICK-3-RT's forward tune read wikitext-2 and code from 14 projects ([sources](../runs/glimmer-tuned/SOURCES.txt)).
- **The first three runs were fixed while they ran**, so their saved scripts are close to what ran, not an exact record. The Bob commit of every run is in
  [`runs/README.md`](../runs/README.md).
- **Our engine, not stock llama.cpp, did the scoring** of the large files. It is llama.cpp with our patches, at a public commit. The files themselves use only
  standard types and load in stock llama.cpp versions that support the model.

## The text, by checksum

`runs/shared/regtext.py` builds the rounding text from wikitext-2 and a checkout of Bob. If yours differs, so will the rounding.

| Run | Bob commit | SHA-256 of the text |
|---|---|---|
| Qwen 4 (four sizes), Glimmer Q4_K_M and Q5_K_M | `6597080a` | `bdf7ebc06722012a63e323a0bcb35e3e3c8e6250472652129dd60c7a3672b3c4` |
| Glimmer IQ4_XS | `bbf7a837` | `0fb75f52b55197c7769e194d51d8f72672a21e0a2e0bdd3ac7e0ab1433dda5b7` |
| Cascade 18, 18.9 and 22.6 GB | `2e7aca3b` | `5897cc165570ec960fcfcdfc21a7053f1a04a80e227625701bfe912881d8a23c` |

The three earlier rounding runs (Glimmer 3-bit, Cascade 14 GB, Qwen 4 Uncensored) took Bob's folders in the order the disk listed them, and we did not keep the
text. So theirs can be built again in kind, but not to the letter. We sorted the folders from then on.
