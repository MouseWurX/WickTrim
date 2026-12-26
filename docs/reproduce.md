# Check our results

One way, and two records. As far as we know nobody outside has done it yet. If you do, open an issue with what you
got, whether it agrees or not.

| | Shows | Needs | Time |
|---|---|---|---|
| [1. The published plans](#1-the-published-plans) | which types our published files hold, and the prices behind them | nothing: a record | |
| [2. Run the whole method on a small model](#2-the-whole-method-on-a-small-model) | every step works, start to finish, with nothing private | a computer with a C++ compiler, better one with a graphics card | many hours on a processor |
| [3. A full-size file, made twice](#3-a-full-size-file-made-twice) | what we got when we made one again | nothing: a record | |

## 1. The published plans

A plan follows from its prices, which doesn't show that the prices are right: those were calculated, and [only partly checked](method.md) by squeezing parts for real.

Our published files were planned from calculated prices, before we tested every part alone at every size. On 25 December 2026 we removed the scripts that
rebuilt those plans, because nothing here should be able to make a plan that way. What they read and what came out is still here: the price tables in
[`runs/prices/`](../runs/prices), and each file's type list, linked in [the table of runs](../runs/README.md). To compare a list with a published file, run
[`tools/gguf_types.py`](../tools/gguf_types.py) on the file.

The scripts are in [the repository's history](https://github.com/MouseWurX/WickTrim/tree/e70309d51f33f138155a6425d00cda031cf75d20). With them, 19 published files came out with every planned type the same. Of the four in-between
Qwen 4 files, three came out the same, and the 29 GB one differed in one small matrix of 340. The 14.31 GB Cascade file could not be rebuilt in full, because one input
of its plan, how much the rounding helped each weight, was not kept: 2 of its 46 weights came out differently.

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
  public tasks from [UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal) and wikitext-2. About half of the text is wikitext-2, counted in full, so most of the words behind the prices are Wikipedia text and not job replies. We keep the jobs private so that the test set they belong to stays useful. You can make
  prices of your own with `wicktrim make --prompts`, but they will not equal ours.
- **What that means for scores.** None of the 163 questions we judge finished models on was used for the prices, but some tuning questions are of
  the same kind with other numbers. The KL divergences here are measured on wikitext-2's test part and on the source code of our engine. The prices
  and the rounding never read either, but some choices leaned on their scores, as the next points say.
- **The Glimmer plans did lean on the Wikipedia test text.** Their prices were put on the scale of six single layers, and those were scored on wikitext-2's test part
  ([script](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-layer-check/glimprobe.sh)). On fresh text our first 3-bit file did fall further behind the
  best rival ([study 34](studies.md#34-two-files-on-fresh-text)). The plans of the 10.67, 11.50 and 14.10 GB files used total scores on both the Wikipedia test text and the code text, so go by their fresh scores. We also chose between versions of those three by the fresh scores, and how far to stretch the first two ([study 48](studies.md#48-glimmer-with-our-rounding-and-half-the-stretch)). NemoChonk's prices were put on the scale of eight layers scored on the Wikipedia test text and on the code text, so go by its fresh scores.
- **Cascade's layer check used another part.** Its single layers were scored on wikitext-2's validation part ([script](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/cascade-14gb/casround.sh)), which shares no
  paragraph with the test part. The 14.31 GB plan used nothing from the test part. The three mixed files (15.19, 16.00 and 17.00 GB) used four numbers from it, the finished files'
  own scores, to weigh one type against another ([`casplan.py`](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/cascade-sizes/casplan.py)). With those files' code scores in their place, the 15.19 GB plan comes out the same, and 9 and 18 of
  the 46 weights change in the other two.
- **The Qwen 4 prices were calculated on another version**, and never checked by squeezing single parts. They come from Qwen 4 35B-A3B Uncensored. The plans were then used on Qwen's own
  weights. Its joining matrices were raised to 8 bits or more afterwards, outside the plan, and we chose that fix by its scores on both test texts.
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
