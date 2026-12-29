---
title: Franken quants paper
emoji: 🧩
colorFrom: green
colorTo: gray
sdk: static
pinned: false
short_description: One model file built from other makers' parts
---

# Franken quants: one model file built from parts other people already squeezed

MouseWurX · December 29, 2026 · First draft

> **First draft.** The first model, Dory2 4B, is finished and [public](https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF). Tests on the second, Inkling 2 Mini 26B, are still running, and section 5 says which. The test texts are short.

## Abstract

Quantized (“squeezed”) versions of open models are published by many people, each in a few sizes. We ask whether a new size can be put together from parts of those finished files, without squeezing anything again.

It can. A GGUF file keeps every matrix as a separate part, and parts from different makers fit together when they come from the same original model. On NVIDIA’s Dory2.0 4B, files joined this way had 7% and 8% less error than the best files of the same size from other makers. They were still 4% and 15% behind our own released files, which cost more to make. Joining one took under a minute on a fast line, and about seven minutes on a home laptop. When we uploaded two of them, only 2.3% of the bytes had to be sent.

The result has three limits. The gains came from choosing better among **one** maker’s files, and adding more makers changed nothing. The choice relied on a part-by-part test that had cost us $23.62. And on Inkling 2 Mini, planned from much cheaper tests, the joined file matched or beat the published files closest to its size, but a published file 13% bigger had less than half its error.

Joining published files is not a new idea. Section 2 lists the people who did it before us.

## How this work was done

I’m not an engineer, and I have no formal training in this field. The idea came from wondering why we were paying to squeeze models that other people had already squeezed well. AI assistants wrote the programs, ran the tests and helped write this paper.

We found most of the earlier work below while writing. If we’ve missed someone or got something wrong, please tell us and we’ll correct it.

My bar for this was simple: a joined file doesn’t have to win. It has to be about as good, cost less and save time.

## 1. The idea

A large open model often comes from each maker in only one or two sizes. Someone at home may want the size in between. Squeezing it themselves means downloading the full weights and often renting a machine.

If two makers started from the same original weights, a part from one file should fit in the other. So a new size can be put together from parts that are already on the internet, and only those parts have to be fetched.

## 2. Earlier work

These are the closest projects we found and read.

| Who | What they did | What is different here |
| --- | --- | --- |
| [JigSawPT, llama.cpp discussion 29399](https://github.com/ggml-org/llama.cpp/discussions/29399) (September 2026) | Copied parts byte for byte from two Unsloth files of GLM-5.3-Flash. 53.3% against 50.7% on 300 questions, which they call a tie | One maker, and a rule set by hand |
| [regrtghsreg, Qwen3.6 35B MixDense](https://huggingface.co/regrtghsreg/Qwen3.6-35B-A3B-MixDense-GGUF) | Byte copies: dense parts from one Unsloth file, experts from another. Publishes the joining script | One maker, one rule for each kind of part |
| [patrickbdevaney, Kimi K3.1 Pro for one 24 GB card](https://huggingface.co/patrickbdevaney/Kimi-K3.1-Pro-24GB-GPU-GGUF) (December 2026) | Joins two makers in one 566 GB file: [KarLexAI’s](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF) experts, byte for byte, with their own 3-bit version of the other parts. Script, checksums and measurements are public | They squeeze part of it themselves, to fit one card. We only choose among finished parts |
| [Thireus’ GGUF Tool Suite](https://github.com/Thireus/GGUF-Tool-Suite) | Plans a type for every part, then downloads and joins them | Its parts are all made by its own author for this purpose |
| [CALM: CKA-guided modular quantization](https://arxiv.org/abs/2512.16282) (Zhang, Zhang, Cheng) | Squeezes a model with several methods and picks one method for each layer | They squeeze everything themselves |

We did not find anyone who builds a file only from other makers’ finished parts, several makers at once, by a measured plan. That is only what our search turned up. What we describe here was independently developed, and the people above were there before us.

### A close relative: merging different models

[Uni-Merge](https://github.com/inclusionAI/Uni-merge) (inclusionAI, December 2026) also builds one model out of other people’s published work, without training. It combines up to 16 fine-tuned models that started from the same base model. Their [CalibFlow paper](https://arxiv.org/abs/2612.38977) describes the method.

- **What is alike:** both start from finished open models, need no training, and use a small set of sample texts to decide what matters.
- **What they join:** Uni-Merge joins what different models have learned, such as math, code and reading pictures. A Franken file joins differently squeezed copies of one model, so it learns nothing new.
- **How they join it:** Uni-Merge’s CADS-Flow code calculates a new matrix from all the fine-tunes’ changes to the base. In a Franken file every matrix is an unchanged copy from one maker.
- **What comes out:** Uni-Merge aims for a more capable model, which is then squeezed like any other. A Franken file aims to lose less at a small size.

The two could follow each other: merge first, then join the squeezed versions. We have not tried that.

## 3. How a file is made

1. **Check that the parts fit.** Read only the header of every maker’s file (a few megabytes) and compare part names, shapes and settings. Leave out changed models: fine-tunes, cut files and uncensored versions.
2. **Put a price on every part.** The price is how much error a part adds at each size. It can come from testing the part, or be guessed from public data: rounding error against the original weights, the makers’ importance files and any published score table.
3. **Plan.** Pick one version of each part so that the total price is smallest and the file is no bigger than the file it’s compared with.
4. **Join.** Fetch only the chosen parts, byte for byte, and write one ordinary GGUF. Nothing is squeezed again. The joining program writes down where every part came from, with its SHA-256.
5. **Score.** Compare the joined file with the makers’ own files on text no plan has seen.

### 3.1 How it is scored

The score is the error against the full model: how far the next-word odds move away (mean KL divergence, lower is better). There are six kinds of text: Wikipedia, code, medicine, science, math and tool calls. Each counts the same, and both files are compared piece by piece.

- **Win:** at least 2% less error overall, more than twice the noise, and not worse on any kind of text.
- **Tie:** within twice the noise overall, and no kind of text clearly lost.
- **Loss:** anything else.

These rules, the list of files and the questions were written down before the first score. Later additions are dated and say what had already been seen.

## 4. Dory2 4B: better than other makers’ files of the same size

NVIDIA’s Dory2.0 4B has 63 files from nine makers, and all of them hold the same 774 parts. The best outside files near these sizes are Xylolabs’ (IQ3_M at 2.05 GB and IQ4_XS at 2.40 GB). Every joined file compared with them has at most as many bytes.

The table shows the change in error against the file in the second column, averaged over the six kinds of text. Minus is better.

| Joined file | Compared with | At 2.05 GB | At 2.40 GB |
| --- | --- | --- | --- |
| Parts from all eight of Xylolabs’ files | Xylolabs’ own file | −7% (win) | −8% (win) |
| Parts from five makers | Xylolabs’ own file | −7% (loss by our rules) | −9% (win) |
| Parts from five makers | Parts from Xylolabs only | 0% (tie) | −1% (tie) |
| Parts from four makers who round the ordinary way | The best of their own files near that size | −37% (win) | −21% (win) |
| One file only from each of five makers | Xylolabs’ own file | +9% (loss) | +39% (loss) |
| Parts from Xylolabs only | The same plan, squeezed by us the ordinary way | −21% (win) | −16% (win) |
| Parts from Xylolabs only | Our own released file, planned and rounded by us | +4% (loss) | +15% (loss) |
| Planned from free public data only, first try | Xylolabs’ own file | +16% (loss) | +67% (loss) |
| Planned from free public data only, second and last try | Xylolabs’ own file | +3% (loss) | −2% (tie) |

The second row at 2.05 GB counts as a loss although its average is 7% better. It was 2% worse on science, and our rules don’t allow a win that is worse on any kind of text.

The text is short: six pieces of 192 words for each kind. Gaps under about 3% can’t be told from nothing.

### 4.1 What this shows

- **Joining works.** The joined files open and score like any other file, and nothing was squeezed again.
- **A better plan is enough.** Xylolabs’ parts are the same ones they published. Choosing among their eight files by measured prices took off 7 to 8% of the error.
- **More makers added nothing here,** because one maker had the best rounding and eight sizes to choose from. Even when the planner could pick from five makers, more than 99% of the bytes came from Xylolabs.
- **More makers help when no single file is good.** The four ordinary makers’ parts made a much better file than any of them published.
- **You inherit careful rounding.** Squeezing the same plan ourselves the ordinary way gave a worse file.
- **Our own rounding still wins** where we paid for it. The joined file is the cheaper choice, not the best one.
- **The plan is the expensive part.** All the wins against Xylolabs came from part prices we had paid $23.62 to measure. Public data alone only got us level.

### 4.2 Does it still answer?

We asked the two public files (the five-maker ones) 100 things each on a home laptop, always taking the likeliest word.

| File | Short questions right | Tool calls right | Long answers that got stuck |
| --- | --- | --- | --- |
| The full model, 8.2 GB | 12 of 12 | 46 of 48 | 0 of 40 |
| Joined, 2.4 GB | 12 of 12 | 45 of 48 | 0 of 40 |
| Joined, 2.1 GB | 12 of 12 | 46 of 48 | 0 of 40 |

This shows that the files hold together. It’s too small a test to rank them.

## 5. Inkling 2 Mini 26B: a mixed result

Inkling 2 Mini is a mixture-of-experts model, and most of its bytes are experts. We had no paid part test for it. The plan came from 29 part tests that ran for 51 minutes on four processor cores, at no cost.

We made two files of 10.30 GB. One takes parts from five makers. The other takes parts from Xylolabs’ files only. The five-maker file was named the main one beforehand.

| File | Size | Error, average of six kinds of text |
| --- | --- | --- |
| ISTA-DASLab Q2_K_XL | 9.79 GB | 0.074 |
| **Joined, Xylolabs’ parts only** | 10.30 GB | 0.050 |
| **Joined, five makers** | 10.30 GB | 0.054 |
| bartowski IQ2_XXS | 10.32 GB | 0.072 |
| ISTA-DASLab IQ3_XXS | 10.61 GB | 0.050 |
| Xylolabs IQ3_XXS | 11.66 GB | 0.021 |

| Joined file | Compared with | Change in error | Noise | Verdict |
| --- | --- | --- | --- | --- |
| Xylolabs’ parts only | bartowski, 10.32 GB | −30% | 6% | win |
| Xylolabs’ parts only | ISTA-DASLab, 9.79 GB | −31% | 6% | win |
| Xylolabs’ parts only | ISTA-DASLab, 10.61 GB | 0% | 6% | tie |
| Xylolabs’ parts only | Xylolabs, 11.66 GB | +136% | 8% | loss |
| Five makers | bartowski, 10.32 GB | −24% | 6% | win |
| Five makers | ISTA-DASLab, 10.61 GB | +8% | 6% | tie |
| Five makers | Xylolabs’ parts only | +8% | 3% | loss |

- **Close to its size, it does well.** It beats two published files and ties a third that is 3% bigger.
- **The next size up is far better.** Xylolabs’ own 11.66 GB file has less than half the error for 13% more bytes. If it fits, take that one.
- **At that bigger size we made it worse.** We also joined an 11.65 GB file from Xylolabs’ parts. It had 38% more error than Xylolabs’ own file, a clear loss.
- **Several makers lost to one again.** The planner took 3.0 GB from bartowski because it looked slightly better on paper. It wasn’t.
- **The planner’s forecast was wrong in both directions.** It expected an error of 0.032 to 0.035 for our files, and got 0.050 to 0.054. It expected 0.074 for ISTA-DASLab’s 10.61 GB file, which scored 0.050. Rounding error seems to undervalue files made with learned rounding, and our short part tests seem to have made the early layers look too cheap to squeeze.

### 5.1 Still being tested

- **A second and last try at 10.3 GB.** It starts from Xylolabs’ good 11.66 GB file and swaps in only as many of Unsloth’s smaller expert parts as the size needs. Its rules were written down before any score.
- **Real answers from the Inkling files,** the way Dory2’s were asked.

We’ll add these results here, whichever way they go.

## 6. What it costs

The point is that nobody has to squeeze anything again. These times and dollars come from our own logs. Anything calculated is marked as an estimate.

| Step | Time | Fetched | Dollars |
| --- | --- | --- | --- |
| Dory2: join one file, fast line | 31 to 41 seconds | 2.1 to 2.5 GB | 0 |
| Dory2: join one file, home laptop, checksum included | 6 min 38 s and 7 min 34 s | 2.1 and 2.5 GB | 0 |
| Dory2: upload two files from the home laptop | 68 seconds | 0.1 GB sent | 0 |
| Inkling 2 Mini: join one file of 10.3 GB, fast line | 1 min 42 s | 10.3 GB | 0 |
| Dory2: read the public planning data | 3.6 minutes | 2.6 GB | 0 |
| Inkling 2 Mini: 29 part tests on four processor cores | 51 minutes | 8.3 GB, plus the 22.9 GB reference | 0 |
| Dory2: our full part test on rented cards | about 21 hours | not logged | 23.62 |
| Dory2: squeeze three sizes ourselves with learned rounding, scoring included | about 16 minutes of rounding | not logged | 3.03 |
| Dory2: squeeze four small sizes and one held back | not logged | not logged | 5.65 |

**The Dory2 comparison needs care.** The files that beat Xylolabs’ were planned from the $23.62 part test, which we had already paid for. Somebody starting from nothing would pay for a test like it, or plan from public data. The public plan was free and came out level at 2.40 GB and 3% behind at 2.05 GB.

**There may be a middle way.** A separate test of ours planned Dory2 from 1,032 short tests, starting from another maker’s 3.1 GB file. It took 3.2 hours on a laptop’s RTX 3060 and cost no money. Its plans had 21% more error at 2.05 GB and 20% more at 2.40 GB than plans from the paid test, when both were squeezed the ordinary way. We haven’t yet scored files joined from those plans.

**Uploading is almost free too.** Hugging Face stores files in chunks of about 64 KB and keeps each chunk once. When we uploaded both Dory2 files, only 104 MB of 4.46 GB was really sent. The other 97.7% was already there, in the makers’ own files. At the same 1.84 MB/s, sending everything would have taken about 40 minutes (estimate). For a large model on a home line, that matters more than the join.

## 7. What goes wrong

- **Same name, same shape, other units.** Inkling 2 Mini’s makers store the experts in two ways. Unsloth, Xylolabs and ggml-org’s NVFP4 file keep a small scale (about 0.00004) in a separate part next to the weight. Bartowski, ISTA-DASLab and AtomicChat write it into the weight. A joiner that only checks names and shapes would mix the two and make a broken file. Ours moves the scale together with its weight.
- **Another layout for the same model.** Unsloth’s main folder for Inkling 2 Mini uses a different layout from its Mainline_Support folder. Only the second one fits the other makers’ files.
- **Rounding error can’t compare makers on every part.** Xylolabs’ versions of Dory2’s loop parts differ from NVIDIA’s by more than the parts’ own size, and the files still score very well. We found no published importance data for those parts, so public data says nothing about them.
- **Public data alone can fool the planner.** Our first plan from public data promised 36% less error at 2.05 GB and gave 16% more. At 2.40 GB it promised 49% less and gave 67% more. It had squeezed the input table too hard, because the public data made that look cheap. A second plan, held closer to a file known to be good, came out much better.
- **Changed models look the same.** Fine-tuned, cut and uncensored versions often have the same names and shapes. They have to be left out by reading their pages.

## 8. What we have not shown

- **Real work.** The scores say how far a file’s next-word odds move from the full model’s. They don’t say whether its answers are good. That takes tasks with right and wrong answers.
- **Long texts.** Each scored piece is under 200 words, so nothing here covers long chats.
- **Large models.** Dory2 4B and Inkling 2 Mini 26B are both small enough for a home computer. Very large models, where a missing size hurts most, are untested.
- **Speed.** We haven’t timed the joined files against the makers’ own.
- **Uploading in general.** We have measured the skipped upload on one model only.
- **Tuning afterward.** [Norm Tweaking](https://arxiv.org/abs/2309.02784) (Li and others) and [SandwichQuant](https://arxiv.org/abs/2608.24173) (Xia, Pang) adjust the small norm weights after squeezing to win back quality. We’d like to try a version of that without training on a joined file. We found nobody who has, and we haven’t yet either.

## 9. Credits, licences and files

These files are other people’s work, joined. Every part of every joined file is a byte-for-byte copy from one of these pages.

| Model | Makers whose parts we used | Licence |
| --- | --- | --- |
| [Dory2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), by NVIDIA | [Xylolabs](https://huggingface.co/Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), [niruai](https://huggingface.co/niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) and [HollowRose](https://huggingface.co/HollowRose/Dory2.0-4B-GGUF) in the public files; also [netprojects](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-GGUF) and [superbolt-labs](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF) in test files | OpenMDW-1.1 |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), by Thinking Machines | [Xylolabs](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF), [bartowski](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF), [AtomicChat](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | Apache-2.0 |

- **Planning data:** netprojects’ published importance file, and Xylolabs’ published table of scores for both models.
- **The engine:** [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp).
- **Our own files** compared in section 4 are the [Wicked Dory2.0 4B](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF) ones.

Both licences allow a file like this to be shared as long as the licence and notices travel with it. Xylolabs’ notice for Inkling also points to Thinking Machines’ [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/), so a joined Inkling file has to carry that too.

None of the makers named here took part in this work or endorses it. The joining program, the plans and the list of where every part came from are in the [`make` folder](https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF/tree/main/make) of the Dory2 page.
