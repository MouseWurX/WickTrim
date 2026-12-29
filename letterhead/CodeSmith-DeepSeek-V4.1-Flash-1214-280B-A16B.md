---
license: mit
license_link: https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/blob/main/LICENSE
base_model: ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags: [gguf, deepseek, deepseek-v4.1, moe, expert-pruning, coding, llama.cpp]
---

<div style="display:flex;justify-content:space-between;align-items:center">
<a href="https://github.com/MouseWurX/lamplight" style="display:inline-block"><img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lamplight-tile.svg" width="56" alt="Lamplight logo">&nbsp; <b>Lamplight</b></a>
<a href="https://github.com/MouseWurX/Lightsmith" style="display:inline-block"><b>Lightsmith</b> &nbsp;<img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="56" alt="Lightsmith logo"></a>
</div>

---

<p>
<a href="https://huggingface.co/MouseWurX"><img src="https://img.shields.io/badge/Hugging_Face-MouseWurX-c2700c?logo=huggingface&logoColor=white" alt="MouseWurX on Hugging Face"></a>
<a href="https://github.com/MouseWurX/Lightsmith"><img src="https://img.shields.io/badge/Code-Lightsmith_on_GitHub-c2700c?logo=github&logoColor=white" alt="Lightsmith on GitHub"></a>
<a href="https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"><img src="https://img.shields.io/badge/Quantized_by-ISTA_DASLab-c2700c" alt="Quantized by ISTA DASLab"></a>
<a href="https://huggingface.co/spaces/MouseWurX/Lightwell-paper"><img src="https://img.shields.io/badge/Lightwell-paper-c2700c" alt="Lightwell paper"></a>
<a href="#can-it-see-pictures" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-text-only.svg" alt="Text Only"></a>
<a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-moe.svg" alt="Mixture of Experts"></a>
<a href="https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-666666" alt="License"></a>
</p>

# CodeSmith DeepSeek 1214

### Half the experts, picked for writing code, fixing bugs, security, the terminal and Lean proofs

This is [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) with half of its experts taken out. It's a REAP-style expert-pruned file: whole experts were removed, chosen by how strongly the model calls on them and how much they add. We kept the ones it leans on most for those five kinds of work. The model goes from 121.0 GB to 63.5 GB.

**We didn't quantize this model.** The quant is [ISTA DASLab's IQ1_M file](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF), made from DeepSeek's original, and all credit for it is theirs. We only chose which experts stay and removed the rest. Every part we kept is copied exactly as they made it, so if the cut broke something, that's on us, not them. This is our own version, not an official DeepSeek or ISTA DASLab release.

**Release times**

| what | date and time (UTC) |
|---|---|
| Original's files on Hugging Face | December 14, 2026, 06:05 ([upload history](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/commits/main)) |
| DeepSeek marked it released there | December 14, 2026, 11:39 |
| ISTA DASLab's quant, the file we started from | December 22, 2026, 20:44 ([upload history](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/commits/main)) |
| Our file | December 29, 2026, 00:14 ([upload history](https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/commits/main)) |

Files can be uploaded before a page opens to everyone.

<!-- feedback-top -->
> **Tried it? Please tell us how it went.** Good or bad, your report helps make the next files better. [Here's how to reach us and how to help](#can-you-tell-us-how-it-went).
<!-- /feedback-top -->

<details>
<summary><h2 id="which-file-should-i-download" style="display:inline">Which file should I download?</h2></summary>

You need two files. The first is ours. The second is the model's word table, which we didn't change, so it comes straight from ISTA DASLab's page.

| file | download | where it goes |
|---|---|---|
| [`CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B-63.5GB-IQ1_M.gguf`](https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/resolve/main/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B-63.5GB-IQ1_M.gguf?download=true) | 63.5 GB | graphics card and ordinary memory together |
| [`DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/main/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf?download=true) | 110.6 GB | an SSD. It's read a little at a time, so it doesn't have to fit in memory |

**Take this one if** you want DeepSeek for coding and the whole model doesn't fit. **Take [ISTA DASLab's whole file](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) if** you have room for 121 GB, or you want it for chat, science or a bit of everything.

</details>

## Which experts did we keep, and why?

**What we claim:** this file keeps a high share of the experts the whole model reached for on the kinds of work we picked from. **What we don't claim:** a low KL divergence (KLD), which measures how far a file's next-word choices drift from the whole model's. We haven't measured it for this file. With half the experts gone, expect it to drift.

**Whose texts chose the experts:** our own lessons, all public. They're from our sets for [coding](https://huggingface.co/datasets/MouseWurX/coding-lessons-machine-gradable), [bug fixing](https://huggingface.co/datasets/MouseWurX/bug-fix-lessons-machine-gradable), [security](https://huggingface.co/datasets/MouseWurX/security-and-cve-lessons-machine-gradable), [the terminal](https://huggingface.co/datasets/MouseWurX/terminal-lessons-machine-gradable) and [Lean](https://huggingface.co/datasets/MouseWurX/lean-and-math-lessons-machine-gradable). Some of those build on other people's public collections, and each page says which.

DeepSeek has 384 experts in each of its 40 layers and uses 6 of them for each word. Different kinds of work lean on different experts, so we counted which ones it really uses for coding work and kept the busiest 192 in each layer.

The table shows how much of the whole model's own choices a half picked this way keeps. For the table, we picked from half of our lessons and measured on the other half. The file's own list uses all of them.

| kind of work | its choices that are kept | share of the work those experts did |
|---|---|---|
| **Lean proofs** | **91%** | **97%** |
| **Terminal** | **89%** | **95%** |
| **Security** | **86%** | **92%** |
| **Writing code** | **84%** | **93%** |
| **Bug fixing** | **84%** | **91%** |
| Looking things up | 82% | 90% |
| Puzzles | 79% | 89% |
| Chat | 70% | 79% |

The five in bold are the ones we picked for. Chat, puzzles and lookups were only measured, to see what a coding pick costs them. When the model wants an expert that's gone, it uses its next choice. This shows how much is still there, not how good the answers are. [The job test is further down](#how-does-it-do-on-real-jobs).

<details>
<summary><b>Why we picked them this way</b></summary>

- **By use, on real work.** We ran 60 of our own lessons through the whole model: ten on writing code, eight each on bug fixing, security, Lean and the terminal, and six each on puzzles, lookups and chat. We noted every expert it chose and how much that expert added to the result.
- **By REAP's measurement, added up.** Each time an expert is called, we multiply the router's weight by the size of what the expert adds. REAP averages that over the calls. We add it up, so an expert that's called often counts for more.
- **All five kinds of coding work count the same.** So a kind with longer lessons can't push the others out.
- **Layer by layer.** Every layer keeps exactly 192, because the file format needs the same number in each.
- **The jobs we test with never helped pick.** They're kept apart, so the test stays fair.
- **Why half?** We measured four sizes. At 128 experts the worst coding kind keeps 71% of its choices, at 192 it's 84%, and at 256 it's 93%. A 256 file would be about 82.7 GB. We chose 192 because it nearly halves the size, from 121.0 GB to 63.5 GB, and still keeps most of the coding choices.

Office work, web browsing and long jobs across several apps weren't counted, so we don't know how much of those is left. Counts can also miss an expert that's rarely called but matters a lot when it is.

</details>

## How good is the original model?

**These are the original, full-size model's scores, from the benchmark makers. They are not this file's scores.** We haven't run these tests on our file, and with half the experts gone its scores will differ.

![Scores of the original models, not our file. DeepSeek V4.1 Flash 1214: top open model here, just ahead of Mistral 5 Flash. Real work, overall: DeepSeek 1214 70.24, Mistral 5 Flash 69.97, DeepSeek 1017 67.61, Kimi K3.1 Pro 66.28, GLM-5.4 66.09, Mistral 5 Nano 64.55, MiMo-V2.6 Pro 62.23, Inkling 2 Small 61.34, MiniMax-M3.1 Flash 61.22, Muse Glimmer 1.5 61.18. Coding: Inkling 2 Small 69.8, DeepSeek 1214 67.3, Mistral 5 Flash 66.3, DeepSeek 1017 64.1, Mistral 5 Nano 61.5, GLM-5.4 60.4, Muse Glimmer 1.5 55.6, MiniMax-M3.1 Flash 53.7, Kimi K3.1 Pro 51, MiMo-V2.6 Pro 42. Long jobs on its own: Mistral 5 Flash 46.3, DeepSeek 1214 45.8, GLM-5.4 41.3, Mistral 5 Nano 39.5, DeepSeek 1017 38.8, Kimi K3.1 Pro 38.7, Muse Glimmer 1.5 37, MiMo-V2.6 Pro 36.4, Inkling 2 Small 28.8, MiniMax-M3.1 Flash 25.7. Research: Inkling 2 Small 88.5, GLM-5.4 86, MiMo-V2.6 Pro 84.8, DeepSeek 1214 82.4, Kimi K3.1 Pro 82.1, Muse Glimmer 1.5 81.3, DeepSeek 1017 78.6, MiniMax-M3.1 Flash 76.7, Mistral 5 Flash 76.5, Mistral 5 Nano 68.4. Using a web browser: MiniMax-M3.1 Flash 80.6, MiMo-V2.6 Pro 77.3, Kimi K3.1 Pro 75.9, DeepSeek 1214 70.8, Mistral 5 Flash 69.6, DeepSeek 1017 67.2, GLM-5.4 64.5, Mistral 5 Nano 58, Muse Glimmer 1.5 48.4, Inkling 2 Small 37.1. Reasoning: Mistral 5 Flash 91.6, DeepSeek 1214 91.1, Kimi K3.1 Pro 91.1, Mistral 5 Nano 90.1, DeepSeek 1017 89.1, Inkling 2 Small 87.1, Muse Glimmer 1.5 86.9, GLM-5.4 85.2, MiniMax-M3.1 Flash 82.9, MiMo-V2.6 Pro 79.6. Working with data: Mistral 5 Flash 81.6, DeepSeek 1017 79.5, DeepSeek 1214 79.4, Kimi K3.1 Pro 79.1, Mistral 5 Nano 78.6, Inkling 2 Small 78.2, Muse Glimmer 1.5 77.2, MiMo-V2.6 Pro 72.3, GLM-5.4 72.2, MiniMax-M3.1 Flash 71.4. Design: DeepSeek 1017 80.2, Mistral 5 Flash 78.9, DeepSeek 1214 77.3, Mistral 5 Nano 76.4, Kimi K3.1 Pro 76.3, GLM-5.4 75.8, MiMo-V2.6 Pro 73.5, MiniMax-M3.1 Flash 71.6, Muse Glimmer 1.5 66.3, Inkling 2 Small 65.9.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-codesmith.svg)

Scores: [LiveBench 2.0](https://livebench.ai) (16 December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We drew the chart. Our other pages also show Epoch AI's scores, but Epoch AI hasn't scored 1214 on those tests yet.

**Arena's agent score.** This one comes from people's real tasks, not a fixed test.

![Scores of the original models, not our file. DeepSeek V4.1 Flash 1214: level with the best open models at agent work. Agent work, overall: Kimi K3.1 Pro 1155.9, DeepSeek 1214 1153.8, Mistral 5 Flash 1151.5, GLM-5.4 1132, MiMo-V2.6 Pro 1108, Hy4.1 Flash 1106, DeepSeek 1017 1102.8, Inkling 2 Small 1102.7, GLM-5.3 1101.7, Kimi K3 1099.6. Agent coding: DeepSeek 1214 1187.8, Kimi K3.1 Pro 1186.8, Mistral 5 Flash 1182.3, GLM-5.4 1149.2, Hy4.1 Flash 1147, GLM-5.3 1123.7, DeepSeek 1017 1123.2, Inkling 2 Small 1118.7, MiMo-V2.6 Pro 1112.8, Kimi K3 1105.3. Agent office work: Kimi K3.1 Pro 1160, DeepSeek 1214 1159.8, Mistral 5 Flash 1156.8, GLM-5.4 1142.6, Hy4.1 Flash 1124, DeepSeek 1017 1108.7, MiMo-V2.6 Pro 1107.8, Inkling 2 Small 1104.8, GLM-5.3 1104.3, Kimi K3 1101.7.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-arena-codesmith.svg)

Scores: [Arena](https://arena.ai), Agent Arena board of 23 December 2026. They come from its data file ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), except Hy4.1 Flash, read from its page on arena.ai. We drew this chart too.

<details>
<summary><b>DeepSeek's own scores, and ISTA DASLab's for the quant we started from</b></summary>

DeepSeek measured these on the full-size model:

| test | DeepSeek V4.1 Flash 1214 | the version before it (1017) |
|---|---|---|
| Terminal-Bench 4.1 | 61.1 | 39.2 |
| Terminal-Bench Science 0.1 | 46.5 | 11.3 |
| SWE-sweep | 13.1 | 4.9 |
| OSWorld V2.1 (offline part) | 83.3 | 74.9 |
| THU-ResearchMath | 65.7 | 42.7 |

ISTA DASLab measured the quant we started from, **before we took any experts out**, with thinking on at effort 50:

| test | full-size | their IQ1_M file |
|---|---|---|
| AIME25 | 99.58 | 99.17 |
| GPQA-Diamond | 91.25 | 91.58 |
| LiveCodeBench v6 | 90.67 | 91.24 |

Sources: [DeepSeek's page](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and [ISTA DASLab's page](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#results).

</details>

<details>
<summary><h2 id="how-do-i-run-it" style="display:inline">How do I run it?</h2></summary>

You need llama.cpp with DeepSeek V4.1 support and the `--ple` option, or [Lamplight](https://github.com/MouseWurX/lamplight), our build of it. `--ple` points at the word table:

    llama-server -m CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B-63.5GB-IQ1_M.gguf --ple DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf --jinja -c 32768 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0

The engine works out how much fits on your graphics card and puts the rest in ordinary memory. Keep the word table on an SSD. We've only tried this model on Lamplight, so other builds of llama.cpp are untested with this file. With the same files and `-c` it loaded on Lamplight 59, on one RTX 4090 with 125 GB of memory, and got 4 of 4 short coding and maths questions right.

**DeepSeek's recommended settings**

Temperature 1.0, top-p 1.0, as in the command above. Thinking is on by default. Effort can be low, high (the default) or max, or a number from 1 to 100. Turn thinking off with `--reasoning off`.

</details>

<details>
<summary><h2 id="can-it-see-pictures" style="display:inline">Can it see pictures?</h2></summary>

Treat this one as text only. DeepSeek's original can see pictures, and ISTA DASLab have [its picture files](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF#images). We picked the experts on text alone and haven't tried any pictures, so we don't know what's left of that.

</details>

<details>
<summary><h2 id="is-it-as-good-as-other-peoples-files" style="display:inline">Is it as good as other people's files?</h2></summary>

We don't know yet. The only file we've set it beside is the one it came from, [on our own jobs](#how-does-it-do-on-real-jobs).

Other people have cut this model too. These are the ones we found on December 28, 2026, without the word table:

| maker | experts kept in each layer | size |
|---|---|---|
| [NeXtagG](https://huggingface.co/NeXtagG/DeepSeek-V4.1-Flash-1214-E128-Code-GGUF) | 128 of 384 | 51.4 GB |
| **ours** | **192 of 384** | **63.5 GB** |
| [Blaze Workshop](https://huggingface.co/Blaze-Workshop/DeepSeek-V4.1-Flash-1214-Coder-GGUF) | 256 of 384 | 104.3 GB |
| [HoodLLM](https://huggingface.co/hoodllm/DeepSeek-V4.1-Flash-1214-Coder-192E-GGUF) | 192 of 384 | 107.6 to 169.6 GB |

There may be others. We haven't run any of these on our jobs.

</details>

<details>
<summary><h2 id="how-does-it-do-on-real-jobs" style="display:inline">How does it do on real jobs?</h2></summary>

We asked the whole model and this half the same 90 coding jobs. "Whole model" here is ISTA DASLab's IQ1_M file with every expert. We haven't run DeepSeek's full-size original. No job helped pick the experts. A program checks every answer, and code and proofs are run in a locked-down sandbox.

| kind of job | jobs | whole model | this half |
|---|---|---|---|
| Writing code | 19 | 16 | 16 |
| Bugs from real projects | 25 | 7 | 10 |
| Security | 19 | 10 | 9 |
| Lean proofs | 13 | 6 | 7 |
| Terminal | 8 | 4 | 4 |
| Easy security alarms | 6 | 6 | 5 |
| **All** | **90** | **49** | **51** |

**This doesn't show that the half is better, or that they're equal.** It was one try each. 37 jobs were right both times, 12 only with the whole model and 14 only with the half. With that few jobs, the half could really be about 9 in 100 worse or 13 in 100 better.

- **The half ran out of room more often.** 12 of its answers hit the 8,192-token limit, against 4 for the whole model. It also wrote more: 181,678 tokens against 109,506 for the same jobs.
- **These scores aren't from the file on this page.** They come from the whole file with half of its experts switched off. On a tiny copy of the model, that gives exactly the same numbers as really taking them out. The real file was only checked for [loading and answering](#how-do-i-run-it).
- **Small slips in layout were forgiven,** such as a missing closing line. Counted strictly it's 45 for the whole model and 46 for the half.
- Thinking was off, with DeepSeek's recommended settings.

These aren't the jobs on our other model pages, so don't compare the scores with those.

</details>

<details>
<summary><h2 id="does-it-get-stuck-repeating-itself" style="display:inline">Does it get stuck repeating itself?</h2></summary>

Not measured yet. The half [ran out of room more often](#how-does-it-do-on-real-jobs) in the job test, so set a limit on answer length and tell us if you see it loop.

</details>

<details>
<summary><h2 id="how-fast-is-it" style="display:inline">How fast is it?</h2></summary>

Three short replies, one chat at a time, on Lamplight 59 and rented computers with 125 GB of ordinary memory:

| | graphics card | tokens a second |
|---|---|---|
| **This file** | RTX 4090 | **33.2** |
| Whole file with half its experts switched off | RTX 3090 | 29.3 |
| Whole file | RTX 3090 | 26.0 |

This file was timed on a faster card, so don't compare its speed with the other two. Home computers: not measured yet.

Other engines will differ. Test it on yours if you like, and [share your numbers](#can-you-tell-us-how-it-went).

</details>

<details>
<summary><h2 id="what-is-not-checked-yet" style="display:inline">What is not checked yet?</h2></summary>

- Speed and memory on home computers.
- The jobs on this real file. The scores come from [the whole file with experts switched off](#how-does-it-do-on-real-jobs).
- A second try at the jobs, to tell whether the half really keeps up.
- Thinking on. The job test ran with it off.
- Office work, web browsing, long agent work with tools, and very long chats.
- Science, chat and languages other than English. Expect it to be weaker at the first two than the whole model.
- Pictures.
- Its KL divergence from the whole model.
- The guess-ahead (DSpark) file ISTA DASLab offer for the whole model.
- Other people's cut files on our jobs.

</details>

<details>
<summary><h2 id="can-i-check-this-or-make-my-own" style="display:inline">Can I check this, or make my own?</h2></summary>

Yes. [`keep-experts.json`](https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/blob/main/keep-experts.json) lists the 192 experts we kept in each layer, numbered from 0 as in the original. Every other part of the file is the same as in ISTA DASLab's.

The test jobs and the answers to them stay private, so no model can learn them.

</details>

<details>
<summary><h2 id="how-does-it-work" style="display:inline">How does it work?</h2></summary>

A model like this is a big team of small experts. For each word, a router in every layer picks the few that suit it. Most of the file is experts, so taking some out makes it much smaller.

<details>
<summary><b>Step by step</b></summary>

- **Count:** run lessons through the whole model and note which experts it picks and how much each one adds.
- **Choose:** in each layer, keep the 192 that carry the most across the five kinds of coding work.
- **Cut:** copy those experts, and the matching rows of the router, out of ISTA DASLab's file. Nothing is squeezed or rounded again.
- **Compare:** check every part we kept against the original, byte for byte. We only uploaded the file because they all matched.

We didn't retrain or heal the model after the cut.

</details>

</details>

<details>
<summary><h2 id="which-papers-is-this-built-on" style="display:inline">Which papers is this built on?</h2></summary>

**The original model**

- **DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression** (DeepSeek-AI, 2026; [arXiv 2609.19969](https://arxiv.org/abs/2609.19969)).
- **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** (2026; [arXiv 2601.07372](https://arxiv.org/abs/2601.07372), [code](https://github.com/deepseek-ai/Engram)). It explains the word table, which DeepSeek call Engram.

**The quant, by ISTA DASLab**

- **GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling** (Alireza Dadgarnia and others, 2026; [arXiv 2604.18556](https://arxiv.org/abs/2604.18556), [code](https://github.com/IST-DASLab/GSQ)).
- **Model Compression with Exact Budget Constraints via Riemannian Manifolds**, known as RCO (Michael Helcig and Dan Alistarh, 2026; [arXiv 2605.00649](https://arxiv.org/abs/2605.00649), [code](https://github.com/IST-DASLab/RCO)).

**Picking the experts**

- **REAP the Experts: Why Pruning Prevails for One-Shot MoE compression** (Mike Lasby and others, 2025; [arXiv 2510.13999](https://arxiv.org/abs/2510.13999)). Our way of picking is REAP-style: the same measurement, but [added up instead of averaged](#which-experts-did-we-keep-and-why).

</details>

<!-- feedback -->

## Can you tell us how it went?

**Please do.** Good, bad or broken, tell us how these files run for you. The most useful things to say are your graphics card and memory, the app, the speed, and what it got right or wrong.

- **Comment here:** [start a discussion on this page](https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/discussions/new), or [read what others said](https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/discussions). You need a free Hugging Face account.
- **Comment on GitHub:** [Report a result or a problem in the Lightsmith repo](https://github.com/MouseWurX/Lightsmith/issues/new).
- **Reach me directly:** I'm MouseWurX on both [Hugging Face](https://huggingface.co/MouseWurX) and [GitHub](https://github.com/MouseWurX). Tag @MouseWurX in any discussion or issue.

<details>
<summary><h2 id="can-i-help-build-this" style="display:inline">Can I help build this?</h2></summary>

Yes, and we'd love it. Everything we make is open source, and we can only be as good as the community behind us. Test results, bug reports, ideas, clearer wording and code are all welcome.

Our repos are mapped, so you or your AI model can find your way around quickly:

- **WickTrim**, how we shrink other models: [how to contribute](https://github.com/MouseWurX/WickTrim/blob/main/CONTRIBUTING.md), and [which function does each step](https://github.com/MouseWurX/WickTrim/blob/main/docs/method-to-code.md)
- **Lightsmith**, our local AI assistant: [how to contribute](https://github.com/MouseWurX/Lightsmith/blob/main/docs/CONTRIBUTING.md), [code map](https://github.com/MouseWurX/Lightsmith/blob/main/CODEMAP.md), and [rules for AI agents](https://github.com/MouseWurX/Lightsmith/blob/main/AGENTS.md)
- **Lamplight**, our engine built from llama.cpp: [engine map](https://github.com/MouseWurX/lamplight/blob/lamplight/lamplight/ENGINE-MAP.md), and [where to start, for people and AI agents](https://github.com/MouseWurX/lamplight/blob/lamplight/lamplight/AGENTS.md)
- **Bob**, the assistant that came before Lightsmith: [how to contribute](https://github.com/MouseWurX/Bob/blob/main/.github/CONTRIBUTING.md), and [notes for AI agents](https://github.com/MouseWurX/Bob/blob/main/CLAUDE.md)

We share our [lessons and knowledge packs](https://huggingface.co/MouseWurX/datasets) too, and they need feedback just as much. Good ones to start with are [coding](https://huggingface.co/datasets/MouseWurX/coding-lessons-machine-gradable), [real bug fixes](https://huggingface.co/datasets/MouseWurX/bug-fix-lessons-machine-gradable) and [Bob's lessons](https://huggingface.co/datasets/MouseWurX/bob-lessons-machine-gradable).

</details>

<!-- /feedback -->

<details>
<summary><h2 id="what-else-do-you-make" style="display:inline">What else do you make?</h2></summary>

<table>
<tr><td width="80" height="64"><img src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="48" height="48" alt="Lightsmith logo"></td><td><a href="https://github.com/MouseWurX/Lightsmith"><b>Lightsmith</b></a>, our local AI assistant.</td></tr>
<tr><td width="80" height="64"><img src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="48" height="48" alt="Lightwell logo"></td><td><a href="https://huggingface.co/spaces/MouseWurX/Lightwell-paper"><b>Lightwell</b></a>, the library Lightsmith looks things up in while it answers.</td></tr>
<tr><td width="80" height="64"><img src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lamplight-tile.svg" width="48" height="48" alt="Lamplight logo"></td><td><a href="https://github.com/MouseWurX/lamplight"><b>Lamplight</b></a>, the engine Lightsmith runs models on, built from llama.cpp.</td></tr>
<tr><td width="80" height="64"><img src="https://mousewurx-wicktrim-paper.static.hf.space/logo/bob-tile.svg" width="48" height="48" alt="Bob logo"></td><td><a href="https://github.com/MouseWurX/Bob"><b>Bob</b></a>, the assistant that came before Lightsmith. WickTrim started here.</td></tr>
</table>

</details>


---

<details>
<summary><h2 id="checksums" style="display:inline">Checksums</h2></summary>

| file | sha256 |
|---|---|
| CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B-63.5GB-IQ1_M.gguf | `e076eecd77a541d583915cd51dfd5eb982338538bb14ec0431684fb5126fc238` |
| DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf, on ISTA DASLab's page | `ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a` |

</details>

## Licence and credit

- DeepSeek V4.1 Flash 1214 is DeepSeek's, under the MIT licence (copy in [LICENSE](https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/blob/main/LICENSE); what we changed is in [NOTICE](https://huggingface.co/MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B/blob/main/NOTICE)). "DeepSeek" names only the model this comes from.
- The quant is by [ISTA DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (Deep Algorithms and Systems Lab, Institute of Science and Technology Austria), also MIT.
- Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The papers behind this file have [a section of their own](#which-papers-is-this-built-on).

