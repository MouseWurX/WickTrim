---
license: other
license_name: tencent-hy-license
license_link: LICENSE
base_model: tencent/Hy4.1-flash
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language: [en]
tags: [gguf, wicktrim, imatrix, mixed-precision, moe, hy4.1, hy4.1-flash, llama.cpp]
---

<div style="display:flex;justify-content:space-between;align-items:center">
<a href="https://github.com/MouseWurX/lamplight" style="display:inline-block"><img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lamplight-tile.svg" width="56" alt="Lamplight logo">&nbsp; <b>Lamplight</b></a>
<a href="https://github.com/MouseWurX/Lightsmith" style="display:inline-block"><b>Lightsmith</b> &nbsp;<img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="56" alt="Lightsmith logo"></a>
</div>

---

<img src="https://mousewurx-wicktrim-paper.static.hf.space/logo/wicktrim-card.svg" width="190" alt="WickTrim">

<p>
<a href="https://huggingface.co/spaces/MouseWurX/WickTrim-paper"><img src="https://img.shields.io/badge/Paper-technical_report-c2700c" alt="Paper"></a>
<a href="https://github.com/MouseWurX/WickTrim"><img src="https://img.shields.io/badge/Code-GitHub-c2700c?logo=github&logoColor=white" alt="Code on GitHub"></a>
<a href="https://huggingface.co/MouseWurX"><img src="https://img.shields.io/badge/Hugging_Face-MouseWurX-c2700c?logo=huggingface&logoColor=white" alt="MouseWurX on Hugging Face"></a>
<a href="https://www.youtube.com/watch?v=_x4YjVZVz5Q"><img src="https://img.shields.io/badge/Video-explained-c2700c?logo=youtube&logoColor=white" alt="Video"></a>
<a href="https://huggingface.co/spaces/MouseWurX/Lightwell-paper"><img src="https://img.shields.io/badge/Lightwell-paper-c2700c" alt="Lightwell paper"></a>
<a href="#can-it-see-pictures" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-vision.svg" alt="Capable of Vision"></a>
<a href="https://huggingface.co/tencent/Hy4.1-flash" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-moe.svg" alt="Mixture of Experts"></a>
<a href="https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Tencent_Hy_1.0-666666" alt="License"></a>
</p>

# Wicked Hy4.1 Flash 220B A12B GGUF

### Trimming the wick lets it burn brighter with less

This is [Tencent's Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash), a 220-billion-weight mixture of experts, squeezed very small with WickTrim. Every one of its 512 experts is kept in every layer; nothing is cut. Tencent made the original model. This is our own version, not an official Tencent release, and Tencent doesn't endorse it.

**Release times**

| what | date and time (UTC) |
|---|---|
| Tencent announced the original | December 24, 2026, 04:30 ([Tencent's post](https://x.com/TencentAI_News/status/2135956130430157126)) |
| Original's files on Hugging Face | December 24, 2026, 04:05 ([upload history](https://huggingface.co/tencent/Hy4.1-flash/commits/main)) |
| Our first WickTrim file | December 26, 2026, 18:20 ([upload history](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/commits/main)) |
| All our sizes up | December 27, 2026, 08:50 |

Files can be uploaded before a page opens to everyone.

<!-- feedback-top -->
> **Tried it? Please tell us how it went.** Good or bad, your report helps make the next files better. [Here's how to reach us and how to help](#can-you-tell-us-how-it-went).
<!-- /feedback-top -->

<details>
<summary><h2 id="which-file-should-i-download" style="display:inline">Which file should I download?</h2></summary>

How often each file picks the same next word as Tencent's full-size model:

| file | bits a weight | download | graphics memory it fills | average | Wikipedia | code | jobs | medicine | science | tool calls | long chats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **73.3GB-IQ1_M** | 1.75 | 73.3 GB | 37.5 GB | **81%** | 73% | 89% | 83% | 77% | 74% | 88% | 82% |
| **75.7GB-IQ1_M** | 1.75, small parts at 8 | 75.7 GB | 39.7 GB | [read on other text](#what-do-8-bit-small-parts-change) | | | | | | | |
| **79.9GB-IQ2_XXS** | 2.1 | 79.9 GB | 44.1 GB | **85%** | 78% | 91% | 86% | 82% | 80% | 91% | 85% |
| **82.3GB-IQ2_XXS** | 2.1, small parts at 8 | 82.3 GB | 46.3 GB | [read on other text](#what-do-8-bit-small-parts-change) | | | | | | | |
| the full model, read twice |  |  |  | 97% | 97% | 99% | 97 to 98% | 97% | 96% | 98% | 97% |

![Where each file of Wicked Hy4.1 Flash can sit. Graphics memory for the file alone: 73.3GB-IQ1_M 37.5 GB with the experts on the card, 5.1 GB with them off it; 75.7GB-IQ1_M 39.7 GB with the experts on the card, 7.3 GB with them off it; 79.9GB-IQ2_XXS 44.1 GB with the experts on the card, 5.1 GB with them off it; 82.3GB-IQ2_XXS 46.3 GB with the experts on the card, 7.3 GB with them off it.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/memory-hy41.svg)

**If your card is too small, the experts can move.** Add `--cpu-moe` in llama.cpp and they stay in ordinary memory, so only the teal part has to fit on the card, plus the chat. We worked this out from the files, and we haven't timed them with every expert there.

**If you can fit a 2.1-bit file, take that one,** above all for medicine or science: it strays less on every kind of text. Each size also comes 2.4 GB bigger, with [its small parts at 8 bits](#what-do-8-bit-small-parts-change), for a little less error. In the 73.3 GB file, our rounding made medicine 8% worse and science 11% worse than our own plan before rounding. [On our own held-out jobs](#how-does-it-do-on-real-jobs) the 73.3 GB and 79.9 GB files are too close to call.

<details>
<summary><b>Details</b></summary>

**Same next word** is how often our file's first choice for the next word is the same as the full-size model's. The last row is the ceiling: even the full model doesn't match itself perfectly when it reads the same text twice. A different word isn't always a wrong one, so look at [the job scores](#how-does-it-do-on-real-jobs) too. A plain file of the same size matches less often on every kind of text, by 0.3 to 5.2 points at 1.75 bits and 0.8 to 2.8 points at 2.1.

Bits a weight are for the experts, which are most of the model. **Graphics memory** is for the model alone. We worked it out from the file, with the word table and the word embeddings in ordinary memory. The chat needs some room on top. We haven't yet measured how llama.cpp really splits these files.

</details>

**Download each size whichever way suits you.** The model inside is the same, so take only one:

| size | one file | two pieces |
|---|---|---|
| **73.3GB-IQ1_M** | [download](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M.gguf?download=true) | [piece 1](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M-00001-of-00002.gguf?download=true), [piece 2](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M-00002-of-00002.gguf?download=true) |
| **75.7GB-IQ1_M** | [download](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-75.7GB-IQ1_M.gguf?download=true) | [piece 1](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-75.7GB-IQ1_M-00001-of-00002.gguf?download=true), [piece 2](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-75.7GB-IQ1_M-00002-of-00002.gguf?download=true) |
| **79.9GB-IQ2_XXS** | [download](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-79.9GB-IQ2_XXS.gguf?download=true) | [piece 1](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-79.9GB-IQ2_XXS-00001-of-00002.gguf?download=true), [piece 2](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-79.9GB-IQ2_XXS-00002-of-00002.gguf?download=true) |
| **82.3GB-IQ2_XXS** | [download](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-82.3GB-IQ2_XXS.gguf?download=true) | [piece 1](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-82.3GB-IQ2_XXS-00001-of-00002.gguf?download=true), [piece 2](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/Wicked-Hy4.1-Flash-220B-A12B-82.3GB-IQ2_XXS-00002-of-00002.gguf?download=true) |

- **One file** is the simplest, and all you need for text.
- **To ask about pictures,** download [the picture reader](#can-it-see-pictures) as well. It is a separate file.
- **Two pieces** go in one folder, and you point llama.cpp at the first. The second is the word table (Engram, 35.6 GB at 4 bits), the same for every size, so if you want more than one size, download it once and save a copy under each size's name.

</details>

## How much error, and on what?

**Error** is how far our file strays from Tencent's full-size model when it picks its next word (KL divergence), on fresh text written in the model's own turn. Lower is better, and 0 would be a perfect copy.

![Hy4.1 Flash 220B: error on Wikipedia text, lower is better. WickTrim: 73.3 GB 0.554, 79.9 GB 0.401; Plain files: 73.4 GB 0.803, 79.9 GB 0.517, 85.8 GB 0.345; other makers: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/hy41-lines-wiki.svg)

More error means different answers, not always worse ones. [Here's our paper on why.](https://huggingface.co/spaces/MouseWurX/Different-is-not-worse)

**The 73.3 GB file has 18% less error on average than the plain file of the same size.** It has less on 6 of 7 kinds of text, and is about level on tool calls. Our rounding cut the error on Wikipedia, code and jobs, but made it worse on medicine and science.

**The 79.9 GB file has 16% less error on average than the plain file of the same size,** and less on all 7 kinds of text. It is our plan **without** our rounding: rounding it cut the error on Wikipedia, code and jobs but made medicine, tool calls and science worse, so we didn't publish the rounded version. Every matrix in this file was checked byte for byte against the one we scored.

<details>
<summary><b>More</b></summary>

![Hy4.1 Flash 220B: error on code, lower is better. WickTrim: 73.3 GB 0.237, 79.9 GB 0.154; Plain files: 73.4 GB 0.346, 79.9 GB 0.210, 85.8 GB 0.131; other makers: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/hy41-lines-code.svg)

![Hy4.1 Flash 220B: error on our kind of jobs, lower is better. WickTrim: 73.3 GB 0.169, 79.9 GB 0.137; Plain files: 73.4 GB 0.256, 79.9 GB 0.149, 85.8 GB 0.111; other makers: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/hy41-lines-jobs.svg)

![Hy4.1 Flash 220B: error on medicine, lower is better. WickTrim: 73.3 GB 0.606, 79.9 GB 0.401; Plain files: 73.4 GB 0.670, 79.9 GB 0.456, 85.8 GB 0.298; other makers: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/hy41-lines-medicine.svg)

![Hy4.1 Flash 220B: error on science, lower is better. WickTrim: 73.3 GB 0.721, 79.9 GB 0.507; Plain files: 73.4 GB 0.835, 79.9 GB 0.603, 85.8 GB 0.415; other makers: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/hy41-lines-science.svg)

![Hy4.1 Flash 220B: error on tool calls, lower is better. WickTrim: 73.3 GB 0.465, 79.9 GB 0.338; Plain files: 73.4 GB 0.482, 79.9 GB 0.376, 85.8 GB 0.231; other makers: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/hy41-lines-tools.svg)

![Hy4.1 Flash 220B: error on long chats, lower is better. WickTrim: 73.3 GB 0.504, 79.9 GB 0.359; Plain files: 73.4 GB 0.569, 79.9 GB 0.410, 85.8 GB 0.296; other makers: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/hy41-lines-long.svg)

These charts set our 73.3 GB and 79.9 GB files against plain files, which have every expert at one standard type and the rest the same as ours. We made the plain ones to compare; they aren't published. We've also read a plain file at 2.42 bits, where we have no file of our own. No other maker's Hy4.1 file has been scored on this text yet.

**Why round one and not the other?** At 1.75 bits our rounding cut the error by 15% on Wikipedia, 13% on code and 21% on our jobs. That was too good to leave out, even though it made medicine and science worse. At 2.1 bits the gains were there too, but the harm was bigger: science 22% worse, tool calls 17% and medicine 9%. That wasn't good enough, so we left that file unrounded.

</details>

<details>
<summary><h3 id="what-do-8-bit-small-parts-change" style="display:inline">What do 8-bit small parts change?</h3></summary>

The 75.7 GB and 82.3 GB files are the 73.3 GB and 79.9 GB ones with the other squeezed parts, all but the experts and the word table, raised to 8 bits: attention, the shared expert, the dense layers, the embeddings and the output. The experts and the word table are the same, byte for byte. We read all four on fresh text that none of them was made or chosen with. **It isn't the text behind the charts and the other tables, so compare these numbers only with each other.**

**At 2.1 bits it helps most on tool calls and science, and makes long chats 0.7% worse.** At 1.75 bits every kind of text gains a little. The next word hardly moves: on this text the 75.7 GB file picks the full model's word 81.0% of the time against 80.9%, and the 82.3 GB file 84.7% against 84.3%.

<details>
<summary><b>The change on each kind of text</b></summary>

| kind of text | 73.3 GB | 75.7 GB | change in error | 79.9 GB | 82.3 GB | change in error |
|---|---|---|---|---|---|---|
| Wikipedia | 0.599 | 0.592 | -1.3% (give or take 0.8%) | 0.473 | 0.468 | -1.0% (give or take 0.7%) |
| code | 0.280 | 0.276 | -1.5% (0.4%) | 0.176 | 0.171 | -2.7% (0.9%) |
| jobs | 0.184 | 0.180 | -2.2% (0.4%) | 0.134 | 0.128 | -4.6% (1.0%) |
| medicine | 0.915 | 0.894 | -2.3% (1.0%) | 0.572 | 0.546 | -4.5% (2.1%) |
| science | 0.613 | 0.603 | -1.6% (1.4%) | 0.419 | 0.392 | -6.5% (3.0%) |
| tool calls | 1.259 | 1.228 | -2.4% (1.4%) | 0.679 | 0.614 | -9.7% (3.6%) |
| long chats | 0.507 | 0.504 | -0.6% (0.9%) | 0.362 | 0.364 | **+0.7%, worse** (0.4%) |
| **average change, each text counting the same** | | | **-1.7% (0.4%)** | | | **-4.1% (0.8%)** |

</details>

</details>

## How good is the original model?

**These are Tencent's original, full-size model's scores, from the benchmark makers. They are not our files' scores.** We haven't run these tests on our files. The error numbers above show how far each of ours strays from the original.

![Scores of the original models, not our files. Hy4.1 Flash 220B-A12B: first here at agent work, by a small margin. Agent work, overall: Hy4.1 Flash 1106, MiMo-V2.6 Flash 1091.6, Qwen4 35B-A3B 1090.17, Mistral 5 Nano 1084.8, GLM-5.3 Flash 1068.02, Hy4 Flash 1057.24, Qwen3.8 Flash-Next 1055.76, MiniMax-M3.1 Flash 1045.09, Hy3 1002.98, Inkling Small 788.86. Agent coding: Hy4.1 Flash 1147, Mistral 5 Nano 1113.69, MiMo-V2.6 Flash 1111.53, Qwen4 35B-A3B 1100.07, MiniMax-M3.1 Flash 1089.97, Qwen3.8 Flash-Next 1088.53, Hy4 Flash 1077.74, GLM-5.3 Flash 1072.65, Hy3 1046.08, Inkling Small 790. Agent office work: Hy4.1 Flash 1124, Qwen4 35B-A3B 1104.16, MiMo-V2.6 Flash 1099.29, Mistral 5 Nano 1091.28, Qwen3.8 Flash-Next 1061.13, Hy4 Flash 1059.95, GLM-5.3 Flash 1059.52, MiniMax-M3.1 Flash 1050.22, Hy3 1022.11, Inkling Small 784.82.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-hy41.svg)

Scores: [Arena](https://arena.ai), Agent Arena board of 23 December 2026. The other models come from its data file ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); Hy4.1 Flash was read from its page on arena.ai. We drew the chart.

Two smaller models we've squeezed are on the same board: [Qwen 4](https://huggingface.co/MouseWurX/Wicked-Qwen4-35B-A3B-GGUF) and [Mistral 5 Nano](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF).

<details>
<summary><h2 id="how-do-i-run-it" style="display:inline">How do I run it?</h2></summary>

    llama-server -m Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M.gguf --jinja -ngl 99 -fa on --temp 0.9 --top-p 1.0 --top-k 0 --min-p 0

If you took the two pieces, use the name that ends in `-00001-of-00002.gguf`. You need llama.cpp from release b13683 on; that is the build we tested with. These are plain GGUF files with standard types, so any llama.cpp-based program that runs Hy4.1 should run them.

**Tencent's recommended settings**

Temperature 0.9, top-p 1.0, as in the command above. Reasoning effort can be high (the default, with thinking) or no_think, for quick answers.

</details>

<details>
<summary><h2 id="can-it-see-pictures" style="display:inline">Can it see pictures?</h2></summary>

Yes. The picture reader is a separate download from the model. Take one picture file (mmproj) from this page and add it to the line above:

    --mmproj mmproj-Wicked-Hy4.1-Flash-220B-A12B-BF16.gguf

| picture file | download | |
|---|---|---|
| [`mmproj-Wicked-Hy4.1-Flash-220B-A12B-BF16.gguf`](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/mmproj-Wicked-Hy4.1-Flash-220B-A12B-BF16.gguf?download=true) | 1.0 GB | full quality |
| [`mmproj-Wicked-Hy4.1-Flash-220B-A12B-Q8_0.gguf`](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/resolve/main/mmproj-Wicked-Hy4.1-Flash-220B-A12B-Q8_0.gguf?download=true) | 0.8 GB | a little smaller |

You need only one, and it fits every size on this page. This is Tencent's own vision part, not squeezed by WickTrim. We tried it with the 73.3 GB file on five pictures (shapes, a receipt, a bar chart, a newspaper front page, a screenshot of code). llama.cpp b13683 got 5 of 5 right with each picture file, and Lamplight got 5 of 5 with the full-quality one. That is a quick check, not a benchmark.

</details>

<details>
<summary><h2 id="is-it-as-good-as-other-peoples-files" style="display:inline">Is it as good as other people's files?</h2></summary>

**Our 73.3 GB file did about as well on our held-out jobs as Xylolabs' 3-bit file, which is 1.7 times its size without the word table.** The gap was [too small to call](#how-does-it-do-on-real-jobs). How the error compares is not measured yet.

At these sizes the model strays a lot more than at 3 bits and up, the 1.75-bit file most of all. The charts above set our 73.3 GB and 79.9 GB files against plain files of the same size, the only other files we've scored on that text so far. These files are for machines that can't hold anything bigger. If you have one ordinary graphics card, look at [our smaller models](https://huggingface.co/MouseWurX) instead.

**Other makers have Hy4.1 files about this small too, and one is smaller than our smallest.** These are the ones we found on 27 December 2026. Sizes include the word table:

<details>
<summary><b>Other makers' files near these sizes</b></summary>

| maker | files near our sizes |
|---|---|
| [bartowski](https://huggingface.co/bartowski/Hy4.1-flash-GGUF) | IQ1_S 70.9 GB, IQ1_M 75.0 GB, IQ2_XXS 81.8 GB, IQ2_XS 84.2 GB |
| [AtomicChat](https://huggingface.co/AtomicChat/Hy4.1-flash-GGUF) | IQ1_S 75.0 GB, IQ2_XXS 84.9 GB |
| [ISTA DASLab](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) | IQ2_XXS 171.1 GB: the model is 44.4 GB, and its word table is kept at full precision. With a 4-bit table like ours it would be about 80 GB |
| [webmp3](https://huggingface.co/webmp3/Sakura-Hy4.1-flash-TQ-GGUF) | TQK7 75.6 GB, which needs their own build of llama.cpp |

</details>

We haven't scored any of these on our texts or our jobs yet, so we can't say how ours compare. They join the charts when we do.

</details>

<details>
<summary><h2 id="how-does-it-do-on-real-jobs" style="display:inline">How does it do on real jobs?</h2></summary>

We keep 151 jobs of our own that no plan, no rounding and no training of ours ever saw: code in seven languages, security fixes, Lean proofs, medicine, science, shell, office work and puzzles. A program checks every answer, and code and proofs are run in a locked-down sandbox. 147 of the jobs can be scored for every file. The yardstick is Xylolabs' IQ3_XXS file (64.9 GB without the word table), a 3-bit file 1.5 to 1.7 times the size of the two we've scored, on the same jobs.

| file | jobs passed | Xylolabs IQ3_XXS, same jobs | difference | answers that ran out of words |
|---|---|---|---|---|
| Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M | 108 of 147 | 112 of 147 | -2.7% (give or take 5.0%) | 5 of 151 |
| Wicked-Hy4.1-Flash-220B-A12B-75.7GB-IQ1_M | not measured yet | | | |
| Wicked-Hy4.1-Flash-220B-A12B-79.9GB-IQ2_XXS | 105 of 147 | 112 of 147 | -4.8% (give or take 4.4%) | 6 of 151 |
| Wicked-Hy4.1-Flash-220B-A12B-82.3GB-IQ2_XXS | not measured yet | | | |

**Beside our other models,** against the graphics memory each file needs:

![Jobs passed out of 147 against graphics memory for the file. Dory2 1.5 GB, thinking off: 51.7 jobs, 1.4 GB; Dory2 2.4 GB, thinking off: 62 jobs, 2.2 GB; Dory2 3.0 GB, thinking off: 61.3 jobs, 2.8 GB; Cascade 3 14.3 GB, thinking off: 68 jobs, 13.9 GB, or 2 GB with its experts in ordinary memory; Glimmer 10.7 GB, thinking low: 124 jobs, 10.1 GB; Qwen 4 24.1 GB, thinking off: 105 jobs, 12.3 GB, or 2 GB with its experts in ordinary memory; Mistral 5 Nano 27.3 GB, thinking low: 123 jobs, 27 GB, or 2.7 GB with its experts in ordinary memory; Hy4.1 73.3 GB, thinking off: 108 jobs, 37.5 GB, or 5.1 GB with its experts in ordinary memory.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/jobs-memory.svg)

The more tokens a model writes for a job, the longer you wait for it.

![Tokens written per job, thinking included. Glimmer 10.7 GB 603; Cascade 3 14.3 GB 992; Dory2 3.0 GB 1,097; Dory2 2.4 GB 1,190; Dory2 1.5 GB 1,403; Mistral 5 Nano 27.3 GB 1,418.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/tokens-per-job.svg)

<details>
<summary><b>Its best and worst kinds of job, and our other models' scores</b></summary>

The 73.3 GB file was weakest on Lean proofs (6 of 13, against 8.5) and did better on security fixes (10 of 16, against 8.5). Those are few jobs, so treat both as hints. The 79.9 GB file was weakest on Lean proofs (3 of 13, against 8.5), which is most of its gap; on the other fields it was level or within a job or two. One round for ours and two for the yardstick, thinking off. We haven't run Tencent's full-size original on these jobs, so this shows how our files compare with a 3-bit one, not how much was lost. The 73.3 GB file's gap is too small to call. The 79.9 GB file's is just bigger than the noise.

**The same jobs on our other models:** with thinking on low, [Mistral 5 Nano](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF#how-does-it-do-on-real-jobs) and [Glimmer](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF#how-does-it-do-on-real-jobs). With thinking off, [Qwen 4](https://huggingface.co/MouseWurX/Wicked-Qwen4-35B-A3B-GGUF#how-does-it-do-on-real-jobs), [Cascade](https://huggingface.co/MouseWurX/Wicked-Cascade3-30B-A3B-GGUF#how-does-it-do-on-real-jobs) and [Dory2](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF#how-does-it-do-on-real-jobs). Thinking can change a score, so compare only models that ran the same way.

</details>

</details>

<details>
<summary><h2 id="does-it-get-stuck-repeating-itself" style="display:inline">Does it get stuck repeating itself?</h2></summary>

None of the 302 answers to our real jobs got stuck, 151 each from the 73.3 GB and 79.9 GB files. Each of those two also got 3 of 3 short questions right. The 75.7 GB and 82.3 GB files: not measured yet. The test we give our other models, 10 short questions and 4 long replies: not measured yet.

</details>

<details>
<summary><h2 id="how-fast-is-it" style="display:inline">How fast is it?</h2></summary>

Not measured yet, on rented cards or home ones.

Our own timings will be on [Lamplight](https://github.com/MouseWurX/lamplight), our build of llama.cpp. Other engines will differ. Test the files on yours if you like, and [share your numbers](#can-you-tell-us-how-it-went).

</details>

<details>
<summary><h2 id="what-is-not-checked-yet" style="display:inline">What is not checked yet?</h2></summary>

- Speed (tokens a second), and how much graphics memory a chat really takes.
- The 75.7 GB and 82.3 GB files on our held-out jobs, and against plain files on the charts' text.
- Other makers' files on our error tests, above all [the ones near our sizes](#is-it-as-good-as-other-peoples-files).
- Picture quality beyond a five-picture check, and pictures with the other sizes.
- Tencent's full-size original on our held-out jobs, and long agent work with tools.
- Languages other than English.
- Error and speed in other engines.

</details>

<details>
<summary><h2 id="can-i-check-this-or-make-my-own" style="display:inline">Can I check this, or make my own?</h2></summary>

Partly. The [WickTrim repo](https://github.com/MouseWurX/WickTrim) has [the code](https://github.com/MouseWurX/WickTrim/tree/main/src/wicktrim/scripts) and [a guide to checking our work](https://github.com/MouseWurX/WickTrim/blob/main/docs/reproduce.md). The plans and raw test scores for Hy4.1 aren't there yet. The types each file uses can be read from the file itself.

**Our measurements of this model are a dataset of their own:** [Hy4.1-Flash-Fisher-Factors](https://huggingface.co/datasets/MouseWurX/Hy4.1-Flash-Fisher-Factors). It has the input and output matrices we measured for each part (Fisher factors), so you can estimate what each part costs to shrink without reading text through the model again. Use it to plan your own files. The matrices we rounded are [another dataset](https://huggingface.co/datasets/MouseWurX/Hy4.1-Flash-Rounded-Tensors), ready to drop into a file of your own.

</details>

<details>
<summary><h2 id="how-does-it-work" style="display:inline">How does it work?</h2></summary>

We test every part of the model alone, search for the mix that should stray least at each size, and check the finished files on fresh text.

<details>
<summary><b>Step by step</b></summary>

- **Every part tested alone:** each matrix of the model at each small size, 1,504 tests on six kinds of text (Wikipedia, code, jobs, medicine, science and engineering, tool calls).
- **How errors add up:** 60 whole mixed versions of the model, then a search for the mix with the least forecast error at each size. The best ten were read whole on fresh text, beside the plain file, Xylolabs' layout shrunk to the same size and a version with every small part at Q8_0. A plan was kept only if it beat the plain file, then it was checked again on other fresh text.
- **Our rounding:** each kept plan's matrices were rounded with our own rounding, which lowers each part's error on real inputs, then the finished file was checked once more against the plan with ordinary rounding and against the plain file.
- **8-bit small parts:** for the 75.7 GB and 82.3 GB files we raised every squeezed part but the experts and the word table to Q8_0, then read each new file beside the one it came from.
- **What keeps ordinary rounding:** the router, the joining matrices and the word table's gate stay at full precision; the word table is Q4_0.
- Xylolabs' per-layer layout for their [IQ2_M file](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) was one of the plans compared, and their GGUF header was the template for ours.

</details>

</details>

<details>
<summary><h2 id="which-papers-is-this-built-on" style="display:inline">Which papers is this built on?</h2></summary>

**The original model**

- We found no paper on Hy4.1 Flash. Tencent describe it on [its model page](https://huggingface.co/tencent/Hy4.1-flash).

**How we make the files**

- **NariQ: Sub-3-Bit Quantization for Long-Horizon Agentic Tasks** (Doyeob Kim, Nari Labs, 2026; [arXiv 2611.26157](https://arxiv.org/abs/2611.26157)). Our planner grew from its idea of choosing a size for each part under a fixed total.
- **Model Compression with Exact Budget Constraints via Riemannian Manifolds**, known as RCO (Michael Helcig and Dan Alistarh, 2026; [arXiv 2605.00649](https://arxiv.org/abs/2605.00649), [code](https://github.com/IST-DASLab/RCO)). It chooses types under an exact file size, as our planner does.
- **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers** (Elias Frantar, Saleh Ashkboos, Torsten Hoefler and Dan Alistarh, 2022; [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)). Our rounding measures a part's error as it does, on the inputs that part really gets.
- **GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling** (Alireza Dadgarnia and others, 2026; [arXiv 2604.18556](https://arxiv.org/abs/2604.18556), [code](https://github.com/IST-DASLab/GSQ)). Our rounding has the same goal. The way we search for it is our own, and we don't use their code.

**How we measure them**

- **On Information and Sufficiency** (Solomon Kullback and Richard Leibler, 1951; [Annals of Mathematical Statistics 22(1), 79 to 86](https://doi.org/10.1214/aoms/1177729694)). It's where KL divergence, the error on this page, comes from.

**How to tell whether answers got better or worse**

We marked files of this model this way, and the results are in our paper, the last one in this list.

- **Accuracy is Not All You Need** (Abhinav Dutta and others, 2024; [arXiv 2407.09141](https://arxiv.org/abs/2407.09141)). Two versions can score the same while many answers flip. So we count the answers a change fixed and the ones it broke.
- **Displacement Is Not Direction** (Miloš Nikolić and others, 2026; [arXiv 2606.19558](https://arxiv.org/abs/2606.19558)). Among files close to the original, KL divergence didn't predict which one scored better.
- **Accuracy is Not Enough** (Shahzeb Qamar and others, 2026; [arXiv 2609.07664](https://arxiv.org/abs/2609.07664)). The other side: a score alone can hide how far a squeezed model has moved.
- **On f-Divergences: Integral Representations, Local Behavior, and Inequalities** (Igal Sason, 2018; [arXiv 1804.06334](https://arxiv.org/abs/1804.06334)). Background for the most a score can move at a given KL divergence. The simplest limit is [Pinsker's inequality](https://en.wikipedia.org/wiki/Pinsker%27s_inequality).
- **Positive-Congruent Training: Towards Regression-Free Model Updates** (Sijie Yan and others, 2021; [arXiv 2011.09161](https://arxiv.org/abs/2011.09161)). It names the answers a new version breaks "negative flips".
- **Note on the sampling error of the difference between correlated proportions or percentages** (Quinn McNemar, 1947; [Psychometrika 12, 153 to 157](https://doi.org/10.1007/BF02295996)). McNemar's test says whether fixed against broke could be luck.
- **Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations** (Evan Miller, 2024; [arXiv 2411.00640](https://arxiv.org/abs/2411.00640)). Why a score needs a range beside it.
- **The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing** (Rotem Dror and others, 2018; [ACL Anthology P18-1128](https://aclanthology.org/P18-1128/)). How to pick the right test for luck.
- **Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses** (Daniël Lakens, 2017; [open copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/)). How to show that two versions are the same, within a set margin.
- **Different is not worse** (our own, 2026; [read it here](https://huggingface.co/spaces/MouseWurX/Different-is-not-worse)). It explains why a bigger KL divergence means different answers, which aren't always worse ones.

</details>

<!-- feedback -->

## Can you tell us how it went?

**Please do.** Good, bad or broken, tell us how these files run for you. The most useful things to say are which file you used, your graphics card, the app, the speed, and what it got right or wrong.

- **Comment here:** [start a discussion on this page](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/discussions/new), or [read what others said](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/discussions). You need a free Hugging Face account.
- **Comment on GitHub:** [Report a result or a problem in the WickTrim repo](https://github.com/MouseWurX/WickTrim/issues/new).
- **Reach me directly:** I'm MouseWurX on both [Hugging Face](https://huggingface.co/MouseWurX) and [GitHub](https://github.com/MouseWurX). Tag @MouseWurX in any discussion or issue.

<details>
<summary><h2 id="can-i-help-build-this" style="display:inline">Can I help build this?</h2></summary>

Yes, and we'd love it. Everything we make is open source, and we can only be as good as the community behind us. Test results, bug reports, ideas, clearer wording and code are all welcome.

Our repos are mapped, so you or your AI model can find your way around quickly:

- **WickTrim**, how we shrink models: [how to contribute](https://github.com/MouseWurX/WickTrim/blob/main/CONTRIBUTING.md), and [which function does each step](https://github.com/MouseWurX/WickTrim/blob/main/docs/method-to-code.md)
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
<summary><h2 id="all-the-numbers-and-how-we-measured-them" style="display:inline">All the numbers, and how we measured them</h2></summary>

<details>
<summary><b>Our files beside plain ones, on every kind of text</b></summary>

Error here is the mean KL divergence from Tencent's full-size model. Lower is better. The average counts all seven kinds of text the same. The 75.7 GB and 82.3 GB files were read on other text, so they have [their own table](#what-do-8-bit-small-parts-change).

| file | download | average | Wikipedia | code | jobs | medicine | science | tool calls | long chats |
|---|---|---|---|---|---|---|---|---|---|
| **ours, 73.3GB-IQ1_M** | 73.3 GB | **0.465** | **0.554** | **0.237** | **0.169** | **0.606** | **0.721** | **0.465** | **0.504** |
| ours, 73.3GB-IQ1_M, before our rounding (not published) | 73.3 GB | 0.472 | 0.651 | 0.274 | 0.214 | 0.559 | 0.651 | 0.451 | 0.501 |
| plain file, 1.75 bits (not published) | 73.4 GB | 0.566 | 0.803 | 0.346 | 0.256 | 0.670 | 0.835 | 0.482 | 0.569 |
| **ours, 79.9GB-IQ2_XXS** | 79.9 GB | **0.328** | **0.401** | **0.154** | **0.137** | **0.401** | **0.507** | **0.338** | **0.359** |
| plain file, 2.1 bits (not published) | 79.9 GB | 0.389 | 0.517 | 0.210 | 0.149 | 0.456 | 0.603 | 0.376 | 0.410 |
| plain file, 2.42 bits (not published) | 85.8 GB | 0.261 | 0.345 | 0.131 | 0.111 | 0.298 | 0.415 | 0.231 | 0.296 |

</details>

<details>
<summary><b>How much less error, and the noise</b></summary>

How much less error ours have than the plain file of the same size:

| file | Wikipedia | code | jobs | medicine | science | tool calls | long chats |
|---|---|---|---|---|---|---|---|
| **73.3GB-IQ1_M** | 31% | 31% | 34% | 10% | 14% | 3% | 11% |
| its noise, give or take | 2.4% | 2.3% | 9.1% | 4.7% | 3.3% | 3.1% | 1.6% |
| **79.9GB-IQ2_XXS** | 22% | 27% | 8% | 12% | 16% | 10% | 12% |
| its noise, give or take | 4.2% | 1.8% | 3.3% | 2.1% | 6.4% | 4.3% | 5.4% |

- **Our rounding of the 73.3 GB file** made no clear difference on tool calls and long chats.
- **The 79.9 GB file** scores within 1% of the plan it was written from, on every kind of text.
- **Noise** is how much the number could move with other text of the same kind. "jobs" has only 3 to 4 judging pieces, so it is rough.
- **Long chats** are coding-agent chats 8,192 words deep.
- All of it is fresh text that our plans and our rounding never read.

</details>

</details>

<details>
<summary><h2 id="checksums" style="display:inline">Checksums</h2></summary>

| file | sha256 |
|---|---|
| Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M.gguf | `28202b3bd884faede88c1f4275615987af4aad99180b8d15dd7ff182ec650c98` |
| Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M-00001-of-00002.gguf | `60da17f5b4836341a5f99e9c520fa9943f510760ae8c248fb6de2093a5844526` |
| Wicked-Hy4.1-Flash-220B-A12B-73.3GB-IQ1_M-00002-of-00002.gguf | `72933b75e6928af51042ed992214d0711186176754aea884e845dd357f13dbbc` |
| Wicked-Hy4.1-Flash-220B-A12B-75.7GB-IQ1_M.gguf | `476606e994a184124274eced0c5abcc4dad451a066d03a7d5dbddd20a88a4c09` |
| Wicked-Hy4.1-Flash-220B-A12B-75.7GB-IQ1_M-00001-of-00002.gguf | `9810a8e9ed256e93738c212a9b18d7fbfda50b64121169d28765fa6674e35e84` |
| Wicked-Hy4.1-Flash-220B-A12B-75.7GB-IQ1_M-00002-of-00002.gguf | `72933b75e6928af51042ed992214d0711186176754aea884e845dd357f13dbbc` |
| Wicked-Hy4.1-Flash-220B-A12B-79.9GB-IQ2_XXS.gguf | `55de7288e75fc120a7d43173d2f6a2282f03d3dc87dd3a3f8ebb5e8eefe5a783` |
| Wicked-Hy4.1-Flash-220B-A12B-79.9GB-IQ2_XXS-00001-of-00002.gguf | `eb10af294720e407358e15a28b34f7c8a15936896d62edf49dd5848ab44301c4` |
| Wicked-Hy4.1-Flash-220B-A12B-79.9GB-IQ2_XXS-00002-of-00002.gguf | `72933b75e6928af51042ed992214d0711186176754aea884e845dd357f13dbbc` |
| Wicked-Hy4.1-Flash-220B-A12B-82.3GB-IQ2_XXS.gguf | `04562bc8b3af106fd7c56a17fc57eef3e713cda769a7ea678696eb0b86947da0` |
| Wicked-Hy4.1-Flash-220B-A12B-82.3GB-IQ2_XXS-00001-of-00002.gguf | `3095d6b5053fcb3153fd47b4acfa7dc2abf4bcf5ca78044d15612ee104843b90` |
| Wicked-Hy4.1-Flash-220B-A12B-82.3GB-IQ2_XXS-00002-of-00002.gguf | `72933b75e6928af51042ed992214d0711186176754aea884e845dd357f13dbbc` |
| mmproj-Wicked-Hy4.1-Flash-220B-A12B-BF16.gguf | `b3b45e1927f4f76e6a0ea7657f4a14084dcf0a838a0ba29f4320fa4e0ccebec1` |
| mmproj-Wicked-Hy4.1-Flash-220B-A12B-Q8_0.gguf | `d92d41a7a4c35d8a849fb3af6de6fd1b38a39563053b7ae3db7729588673b650` |

</details>

## Licence and credit

- Hy4.1 Flash is Tencent's, under the Tencent Hy License 1.0 (copy in [LICENSE](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/blob/main/LICENSE); what we changed is in [NOTICE](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF/blob/main/NOTICE)). These files are a derivative work: we changed the weights by quantizing them. "Hy4.1" names only the model they come from.
- Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The papers behind these files have [a section of their own](#which-papers-is-this-built-on).
