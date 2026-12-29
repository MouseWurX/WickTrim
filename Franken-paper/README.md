---
title: Franken-Quanta
emoji: 🧩
colorFrom: green
colorTo: gray
sdk: static
pinned: false
short_description: Functioning Models from pieces of different donors
---

# Franken-Quanta: Functioning Models from pieces of different donors

MouseWurX · December 29, 2026 · First draft

> **First draft.** Both models are public: [Franken Dory2 4B](https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF) and [Franken Inkling 2 Mini 26B](https://huggingface.co/MouseWurX/Franken-Inkling-2-Mini-26B-GGUF). The test texts are short, and section 8 lists what we haven’t shown.

## Abstract

Quantized (“squeezed”) versions of open models are published by many people, each in a few sizes. We ask whether a new size can be put together from parts of those finished files, without squeezing anything again. The goal is to cost less, and to be something a person can do at home. Lower error is a bonus we sometimes got.

It can. A GGUF file keeps every matrix as a separate part, and parts from different makers fit together when they come from the same original model. On NVIDIA’s Dory2.0 4B, files joined this way had 7% and 8% less error than the best files of the same size from other makers. They were still 4% and 15% behind our own released files, which cost more to make. Joining one took under a minute on a fast line, and about seven minutes on a home laptop. When we uploaded two of them, only 2.3% of the bytes had to be sent.

On Inkling 2 Mini 26B, planned from free tests, our first two joined files were a mixed result. A simpler second plan, parts from two makers, had 18% less error than a published file 3% bigger, and 43% less than the two others nearest in size. We joined it, asked it questions and uploaded it from a home laptop, for free.

The results have limits. On Dory2, all the gain came from choosing better among **one** maker’s files, and that choice relied on a part-by-part test that had cost us $23.62. On Inkling, a published file 13% bigger still has about half the error of our best one.

Joining published files is not a new idea. Section 2 lists the people who did it before us.

## How this work was done

I’m not an engineer, and I have no formal training in this field. The idea came from wondering why we were paying to squeeze models that other people had already squeezed well. AI assistants wrote the programs, ran the tests and helped write this paper.

We found most of the earlier work below while writing. If we’ve missed someone or got something wrong, please tell us and we’ll correct it.

My goal was to spend less, with something a person can do at home. So a joined file doesn’t have to win. It has to be about as good, cost less and save time.

## 1. The idea

A large open model often comes from each maker in only one or two sizes. Someone at home may want the size in between. Squeezing it themselves means downloading the full weights and often renting a machine.

If two makers started from the same original weights, a part from one file should fit in the other. So a new size can be put together from parts that are already on the internet, and only those parts have to be fetched. An ordinary home computer can do that, with no graphics card and nothing to rent.

## 2. Earlier work

These are the closest projects we found and read.

| Who | What they did | What is different here |
| --- | --- | --- |
| [JigSawPT, llama.cpp discussion 29399](https://github.com/ggml-org/llama.cpp/discussions/29399) (September 2026) | Copied parts byte for byte from two Unsloth files of GLM-5.3-Flash. 53.3% against 50.7% on 300 questions, which they call a tie | One maker, and a rule set by hand |
| [regrtghsreg, Qwen3.6 35B MixDense](https://huggingface.co/regrtghsreg/Qwen3.6-35B-A3B-MixDense-GGUF) | Byte copies: dense parts from one Unsloth file, experts from another. Publishes the joining script | One maker, one rule for each kind of part |
| [patrickbdevaney, Kimi K3.1 Pro for one 24 GB card](https://huggingface.co/patrickbdevaney/Kimi-K3.1-Pro-24GB-GPU-GGUF) (December 2026) | Joins two makers in one 566 GB file: [KarLexAI’s](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF) experts, byte for byte, with their own 3-bit version of the other parts. Script, checksums and measurements are public | They squeeze part of it themselves, to fit one card. We only choose among finished parts |
| [Thireus’ GGUF Tool Suite](https://github.com/Thireus/GGUF-Tool-Suite) | Plans a type for every part, then downloads and joins them | Its parts are all made by its own author for this purpose |
| [CALM: CKA-guided modular quantization](https://arxiv.org/abs/2512.16282) (Zhang, Zhang, Cheng) | Squeezes a model with several methods and picks one method for each layer | They squeeze everything themselves |

So the main ideas here were already out there. Others had joined finished files byte for byte, had put two makers’ parts in one file, and had planned a size for every part. We came to ours separately, and found most of these projects while writing.

What our search didn’t turn up is all of it together: a file made only from parts that other makers had already published, taken from several makers, with each part chosen by measured prices. Somebody may have done that too. If so, please tell us.

### A close relative: merging different models

[Uni-Merge](https://github.com/inclusionAI/Uni-merge) (inclusionAI, December 2026) also builds one model out of other people’s published work, without training. It combines up to 16 fine-tuned models that started from the same base model. Their [CalibFlow paper](https://arxiv.org/abs/2612.38977) describes the method.

- **What is alike:** both start from finished open models, need no training, and use a small set of sample texts to decide what matters.
- **What they join:** Uni-Merge joins what different models have learned, such as math, code and reading pictures. A Franken file joins differently squeezed copies of one model, so it learns nothing new.
- **How they join it:** Uni-Merge’s CADS-Flow code calculates a new matrix from all the fine-tunes’ changes to the base. In a Franken file every matrix is an unchanged copy from one maker.
- **What comes out:** Uni-Merge aims for a more capable model, which is then squeezed like any other. A Franken file aims to cost less than squeezing the model yourself, and to be something you can put together at home. It only has to be about as good, though some of ours had less error too.

The two could follow each other: merge first, then join the squeezed versions. We have not tried that.

## 3. How a file is made

1. **Check that the parts fit.** Read only the header of every maker’s file (a few megabytes) and compare part names, shapes and settings. Leave out changed models: fine-tunes, cut files and uncensored versions.
2. **Put a price on every part.** The price is how much error a part adds at each size. It can come from testing the part, or be guessed from public data: rounding error against the original weights, the makers’ importance files and any published score table.
3. **Plan.** Pick one version of each part so that the total price is smallest and the file is no bigger than the file it’s compared with.
4. **Join.** Fetch only the chosen parts, byte for byte, and write one ordinary GGUF. Nothing is squeezed again. The joining program writes down where every part came from, with its SHA-256.
5. **Score.** Compare the joined file with the makers’ own files on text no plan has seen.

### 3.1 How it is scored

The score is the error against the full model: how far the next-word odds move away (mean KL divergence, lower is better). There are six kinds of text: Wikipedia, code, medicine, science, math and tool calls. Each counts the same, and both files are compared piece by piece.

- **Win:** at least 2% less error overall, more than twice the noise, and no kind of text more than 2% worse or clearly lost.
- **Tie:** within twice the noise overall, and no kind of text clearly lost. Clearly lost means worse by more than twice that text’s own noise.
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
| Planned from free tests on a home laptop | Xylolabs’ own file | +6% (loss) | −1% (tie) |
| Planned from free tests on a home laptop | The plan from the paid test, Xylolabs’ parts only | +14% (loss) | +7% (loss) |

The second row at 2.05 GB counts as a loss although its average is 7% better. It was 2.4% worse on science, just past the 2% our rules allow on one kind of text.

The text is short: six pieces of 192 words for each kind. Gaps under about 3% can’t be told from nothing.

### 4.1 What this shows

- **Joining works.** The joined files open and score like any other file, and nothing was squeezed again.
- **A better plan is enough.** Xylolabs’ parts are the same ones they published. Choosing among their eight files by measured prices took off 7 to 8% of the error.
- **More makers added nothing here,** because one maker had the best rounding and eight sizes to choose from. Even when the planner could pick from five makers, more than 99% of the bytes came from Xylolabs.
- **More makers help when no single file is good.** The four ordinary makers’ parts made a much better file than any of them published.
- **You inherit careful rounding.** Squeezing the same plan ourselves the ordinary way gave a worse file.
- **Our own rounding still wins** where we paid for it. The joined file is the cheaper choice, not the best one.
- **The plan is the expensive part.** All the wins against Xylolabs came from part prices we had paid $23.62 to measure. Free plans, from public data or from tests on a laptop, only got us level at 2.40 GB and fell a little behind at 2.05 GB.

### 4.2 Does it still answer?

We asked the two public files (the five-maker ones) 100 things each on a home laptop, always taking the likeliest word.

| File | Short questions right | Tool calls right | Long answers that got stuck |
| --- | --- | --- | --- |
| The full model, 8.2 GB | 12 of 12 | 46 of 48 | 0 of 40 |
| Joined, 2.4 GB | 12 of 12 | 45 of 48 | 0 of 40 |
| Joined, 2.1 GB | 12 of 12 | 46 of 48 | 0 of 40 |

This shows that the files hold together. It’s too small a test to rank them.

### 4.3 Can it be tuned afterward?

[Norm Tweaking](https://arxiv.org/abs/2309.02784) (Li and others) and [SandwichQuant](https://arxiv.org/abs/2608.24173) (Xia, Pang) adjust the small norm weights after squeezing to win back quality. We tried a simple relative of that, without training: compare how loud each channel is in the full model and in the squeezed one, and correct the norms and feed-forward weights a little. The size stays the same.

On copies of the two public files it made things worse. On texts it hadn’t been fitted to, the error went up 13% at 2.40 GB and 12% at 2.05 GB. So we dropped it, and the public files are untouched. Our guess, not tested, is that carefully rounded parts are already balanced. Other ways of tuning may still work. We found nobody else who has tuned a joined file.

## 5. Inkling 2 Mini 26B: the second try worked

Inkling 2 Mini is a mixture-of-experts model, and most of its bytes are experts. We had no paid part test for it. The plan came from 29 part tests that ran for 51 minutes on four processor cores, at no cost. Each test read one 192-word piece of each kind of text. The planner multiplied what they said about a layer by the rounding error of each maker’s part, weighted with [ggml-org’s published importance file](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF). To save time, that error was read from 4 of the 128 experts in each layer.

### 5.1 First try: pick every part from scratch

We made two files of 10.30 GB. One takes parts from five makers and was named the main one beforehand. The other takes parts from Xylolabs’ files only. Both were a mixed result, and the planner’s forecast was wrong in both directions. It expected an error of 0.032 to 0.035 for our files, and got 0.050 to 0.054. It expected 0.074 for ISTA-DASLab’s 10.61 GB file, which scored 0.050.

Rounding error seems to undervalue files made with learned rounding, and our short part tests seem to have made the early layers look too cheap to squeeze. A third file, 11.65 GB from Xylolabs’ parts, showed it best: the planner turned a good file into a worse one, with 38% more error than Xylolabs’ own.

### 5.2 Second try: change a good file as little as possible

So the second plan starts from Xylolabs’ own 11.66 GB file and swaps in smaller expert parts from one Unsloth file, only as many as the size needs: 21 of them, 3.4 GB. The part tests still help choose which, but the differences they found are toned down by half. We wrote this down before scoring it, as the last try at this size. There were two candidates, and other texts picked between them. Only the better one was scored on the six test texts, once.

| File | Size | Error, average of six kinds of text |
| --- | --- | --- |
| ISTA-DASLab Q2_K_XL | 9.79 GB | 0.074 |
| **Joined, second try, Xylolabs and Unsloth** | 10.29 GB | 0.042 |
| Joined, first try, Xylolabs’ parts only | 10.30 GB | 0.050 |
| Joined, first try, five makers | 10.30 GB | 0.054 |
| bartowski IQ2_XXS | 10.32 GB | 0.072 |
| ISTA-DASLab IQ3_XXS | 10.61 GB | 0.050 |
| Joined, first try, Xylolabs’ parts only | 11.65 GB | 0.029 |
| Xylolabs IQ3_XXS | 11.66 GB | 0.021 |

| Joined file | Compared with | Change in error | Noise | Verdict |
| --- | --- | --- | --- | --- |
| Second try | bartowski, 10.32 GB | −43% | 6% | win |
| Second try | ISTA-DASLab, 9.79 GB | −43% | 6% | win |
| Second try | ISTA-DASLab, 10.61 GB | −18% | 6% | win |
| Second try | First try, Xylolabs’ parts only | −18% | 6% | win |
| Second try | First try, five makers | −24% | 6% | win |
| Second try | Xylolabs, 11.66 GB | +94% | 7% | loss |
| First try, Xylolabs’ parts only | bartowski, 10.32 GB | −30% | 6% | win |
| First try, Xylolabs’ parts only | ISTA-DASLab, 10.61 GB | 0% | 6% | tie |
| First try, five makers | bartowski, 10.32 GB | −24% | 6% | win |
| First try, five makers | ISTA-DASLab, 10.61 GB | +8% | 6% | tie |
| First try, five makers | First try, Xylolabs’ parts only | +8% | 3% | loss |

- **For its size, it’s the best file we tested.** We tested the makers’ files nearest in size, not all of them.
- **The next size up is still far better.** Xylolabs’ own 11.66 GB file has about half the error for 13% more bytes. If it fits, take that one.
- **Start from a good file.** The same free tests gave a poor plan when they decided everything, and a good one when they only decided where to give way.
- **It didn’t gain everywhere.** On medicine it’s level with the first try (+1%).
- **A second maker helped here,** because Unsloth’s smaller file had parts in the size we needed. Mixing five makers by rounding error didn’t.

### 5.3 Does it still answer?

We asked the second-try file 44 things on the same home laptop, always taking the likeliest word. The passing marks were written down first: 10 short questions, 20 tool calls, and at most one long answer stuck.

| File | Short questions right | Tool calls right | Long answers that got stuck |
| --- | --- | --- | --- |
| Joined, 10.3 GB | 12 of 12 | 22 of 24 | 0 of 8 |

The file didn’t open on the laptop’s 6 GB graphics card, so it ran on the processor alone. That took 38 minutes for all 44, about 5 tokens a second. We haven’t asked the full model the same things.

## 6. What it costs

The goal is to cost less and to be doable at home, so this section matters more than the scores. Nobody has to squeeze anything again. These times and dollars come from our own logs. Anything calculated is marked as an estimate.

| Step | Time | Fetched | Dollars |
| --- | --- | --- | --- |
| Dory2: join one file, fast line | 31 to 41 seconds | 2.1 to 2.5 GB | 0 |
| Dory2: join one file, home laptop, checksum included | 6 min 38 s and 7 min 34 s | 2.1 and 2.5 GB | 0 |
| Dory2: upload two files from the home laptop | 68 seconds | 0.1 GB sent | 0 |
| Inkling 2 Mini: join one file of 10.3 GB, fast line | 1 min 42 s | 10.3 GB | 0 |
| Inkling 2 Mini: join one file of 10.3 GB, home laptop, checksum included | 15 min 26 s | 10.3 GB | 0 |
| Inkling 2 Mini: upload it from the home laptop | 90 seconds | 0.1 GB sent | 0 |
| Dory2: read the public planning data | 3.6 minutes | 2.6 GB | 0 |
| Inkling 2 Mini: 29 part tests on four processor cores | 51 minutes | 8.3 GB, plus the 22.9 GB reference | 0 |
| Dory2: our full part test on rented cards | about 21 hours | not logged | 23.62 |
| Dory2: squeeze three sizes ourselves with learned rounding, scoring included | about 16 minutes of rounding | not logged | 3.03 |
| Dory2: squeeze four small sizes and one held back | not logged | not logged | 5.65 |

**Did we meet the goal?** With Inkling 2 Mini, mostly yes. Its part tests cost nothing and ran on four processor cores with no graphics card, though in the cloud. A home laptop joined the file, ran it and uploaded it, and it had less error than the other makers’ files nearest its size. But it was too big for that laptop’s 6 GB graphics card, and on the processor alone it’s slow. With Dory2, only partly: joining was free and worked at home, but the best plans came from a paid test.

**The Dory2 comparison needs care.** The files that beat Xylolabs’ were planned from the $23.62 part test, which we had already paid for. Somebody starting from nothing would pay for a test like it, or plan from public data. The public plan was free and came out level at 2.40 GB and 3% behind at 2.05 GB.

**We tried a middle way.** We also planned Dory2 at home from 1,032 short tests, starting from another maker’s 3.1 GB file. It took 3.2 hours on a laptop’s RTX 3060 and cost no money. Files joined from those plans came out level with Xylolabs’ own at 2.40 GB and 6% behind at 2.05 GB. So for Dory2, a home plan did no better than downloading Xylolabs’ file. It would only help at a size nobody has published.

**Uploading is almost free too.** Hugging Face stores files in chunks of about 64 KB and keeps each chunk once. When we uploaded both Dory2 files, only 104 MB of 4.46 GB was really sent. The other 97.7% was already there, in the makers’ own files. At the same 1.84 MB/s, sending everything would have taken about 40 minutes (estimate). With Inkling 2 Mini it was 116 MB of 10.29 GB, about 1%. For a large model on a home line, that matters more than the join.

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
- **Uploading in general.** We have measured the skipped upload on two models only.

## 9. Credits, licences and files

These files are other people’s work, joined. Every part of every joined file is a byte-for-byte copy from one of these pages.

| Model | Makers whose parts we used | Licence |
| --- | --- | --- |
| [Dory2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), by NVIDIA | [Xylolabs](https://huggingface.co/Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), [niruai](https://huggingface.co/niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) and [HollowRose](https://huggingface.co/HollowRose/Dory2.0-4B-GGUF) in the public files; also [netprojects](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-GGUF) and [superbolt-labs](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF) in test files | OpenMDW-1.1 |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), by Thinking Machines | [Xylolabs](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF), [bartowski](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF), [AtomicChat](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | Apache-2.0 |

- **Planning data:** netprojects’ published importance file for Dory2, ggml-org’s for Inkling (made from bartowski’s calibration text), and Xylolabs’ published table of scores for both models.
- **The engine:** [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp).
- **Our own files** compared in section 4 are the [Wicked Dory2.0 4B](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF) ones.

Both licences allow a file like this to be shared as long as the licence and notices travel with it. Xylolabs’ notice for Inkling also points to Thinking Machines’ [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/), so a joined Inkling file has to carry that too.

None of the makers named here took part in this work or endorses it. The joining program, the plans and the list of where every part came from are in the [`make` folder](https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF/tree/main/make) of the Dory2 page, and in the [one on the Inkling page](https://huggingface.co/MouseWurX/Franken-Inkling-2-Mini-26B-GGUF/tree/main/make).
