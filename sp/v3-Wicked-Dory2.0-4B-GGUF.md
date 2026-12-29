---
license: other
license_name: openmdw-1.1
license_link: LICENSE
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language: [en]
tags: [gguf, wicktrim, imatrix, mixed-precision, nemotron, nemotron-labs, dory2, dory2.0, looped-model, reasoning, llama.cpp]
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
<a href="#can-it-see-pictures" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-text-only.svg" alt="Text Only"></a>
<a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-dense.svg" alt="Dense"></a>
<a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-looped.svg" alt="Looped"></a>
<a href="https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-OpenMDW--1.1-666666" alt="License"></a>
</p>

# Wicked Dory2.0 4B GGUF

### Trimming the wick lets it burn brighter with less

This is [NVIDIA's Dory2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), a small model that thinks before it answers, made small enough for almost any graphics card. Shrinking a model always makes its answers a little different from the original's. WickTrim works to keep that difference small. NVIDIA made the original model. This is our own version, not an official NVIDIA release, and NVIDIA doesn't endorse it.

**Release times**

| what | date and time (UTC) |
|---|---|
| NVIDIA put up the original's page | December 22, 2026, 17:01. We found no announcement from NVIDIA with a time |
| Original's files on Hugging Face | December 20, 2026, 01:04 ([upload history](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/commits/main)) |
| Our first WickTrim files | December 26, 2026, 15:36 ([upload history](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF/commits/main)) |
| All our sizes up | December 26, 2026, 18:40 |

Files can be uploaded before a page opens to everyone.

<!-- feedback-top -->
> **Tried it? Please tell us how it went.** Good or bad, your report helps make the next files better. [Here's how to reach us and how to help](#can-you-tell-us-how-it-went).
<!-- /feedback-top -->

<details>
<summary><h2 id="which-file-should-i-download" style="display:inline">Which file should I download?</h2></summary>

Pick the biggest one that fits, with some room to spare for the chat itself. Every step down costs something: the 1.5 GB file has 11 times the error of the 2.4 GB one, so take the small ones only when nothing bigger fits.

How often each file picks the same next word as NVIDIA's full-size model:

| file | download | graphics memory it fills | average | Wikipedia | code | medicine | science and engineering | math | tool calls |
|---|---|---|---|---|---|---|---|---|---|
| **1.5GB-IQ2_S** | 1.5 GB | 1.4 GB | **87.0%** | 81.4% | 88.4% | 84.8% | 83.8% | 89.9% | 93.6% |
| **1.6GB-IQ2_M** | 1.6 GB | 1.5 GB | **88.9%** | 84.0% | 90.0% | 87.0% | 86.3% | 91.4% | 94.5% |
| **1.8GB-IQ3_XXS** | 1.8 GB | 1.7 GB | **91.6%** | 88.1% | 92.4% | 90.0% | 89.8% | 93.5% | 95.7% |
| **2.1GB-IQ3_M** | 2.1 GB | 1.9 GB | **93.8%** | 91.2% | 94.4% | 92.6% | 92.6% | 95.1% | 96.9% |
| **2.4GB-IQ4_XS** | 2.4 GB | 2.2 GB | not saved | | | | | | |
| **2.7GB-Q4_K_M** | 2.7 GB | 2.5 GB | not saved | | | | | | |
| **3.0GB-Q5_K_M** | 3.0 GB | 2.8 GB | not saved | | | | | | |

![Where each file of Wicked Dory2 can sit. Graphics memory for the file alone: 1.5GB-IQ2_S 1.4 GB; 1.6GB-IQ2_M 1.5 GB; 1.8GB-IQ3_XXS 1.7 GB; 2.1GB-IQ3_M 1.9 GB; 2.4GB-IQ4_XS 2.2 GB; 2.7GB-Q4_K_M 2.5 GB; 3.0GB-Q5_K_M 2.8 GB.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/memory-dory2.svg)

Everything but the word embeddings has to fit on the card to run at full speed, because this model has no experts to move into ordinary memory.

**On Wikipedia text, Xylolabs' files are better than ours at 1.8, 2.1, 2.7 and 3.0 GB.** Ours have 8%, 5%, 17% and 26% more error there. If that's the kind of text you care about most, take [theirs](https://huggingface.co/Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) at those sizes. On code, medicine, science, math and tool calls, ours are closer to the original.

<details>
<summary><b>Details</b></summary>

**Same next word** is how often our file's first choice for the next word is the same as the full-size model's. 100% would be a perfect copy. A different word isn't always a wrong one, so look at [the questions and tool calls](#does-it-get-stuck-repeating-itself) too. We didn't save this number for the three biggest files. Their error is the lowest of ours, in the charts below.

Xylolabs' files of the same size average 91.2% at 1.8 GB and 93.4% at 2.1 GB, a little under ours. On Wikipedia text theirs match more often, 89.0% against 88.1% and 91.4% against 91.2%.

**Graphics memory** is for the model alone. We worked it out from the file: the download without its word embeddings, which can stay in ordinary memory. The chat needs some room on top.

</details>

</details>

## How much error, and on what?

**Error**, in the charts below, is how far the small model strays from the full one when it picks its next word, averaged over six kinds of text: Wikipedia, code, medicine, science and engineering, math, and tool calls. It's measured against NVIDIA's full-size original, so lower means closer to that, and 0 would be a perfect copy. At 1.5 and 1.6 GB Xylolabs have no file, so there we compare with llama.cpp's own recipe for a file of about that size or a little bigger, which we made ourselves.

The types are different recipes, so the fair test is two files of the same size. On average, ours has the least error of every file we've scored at each of these seven sizes, though at 3.0 GB it's only 2% less than Xylolabs'.

These charts show every maker whose files we've scored near these sizes, including where theirs beat ours. Theirs do on Wikipedia text at 1.8, 2.1, 2.7 and 3.0 GB (Xylolabs). The first chart is the average and the others are one kind of text each, with the small files (up to 2.2 GB) on the left and the bigger ones on the right. The right side is zoomed in, because the errors there are far smaller.

![Dory2.0 4B: error, average of six kinds of text, lower is better, small files on the left and bigger ones on the right. Small files: WickTrim: 1.53 GB 0.1035, 1.65 GB 0.0724, 1.83 GB 0.0420, 2.05 GB 0.0223; Xylolabs: 1.83 GB 0.0493, 2.06 GB 0.0263; llama.cpp mix: 1.53 GB 0.3270, 1.72 GB 0.1127; before rounding: 1.53 GB 0.1267, 1.65 GB 0.0884, 1.83 GB 0.0582, 2.05 GB 0.0317; niruai: 1.72 GB 0.2081, 1.94 GB 0.0800, 2.11 GB 0.0634; HollowRose: 1.72 GB 0.3977; netprojects: 1.83 GB 0.1171; JoaoZaokk: 2.18 GB 0.0624; superbolt-labs: 2.16 GB 0.0874. Bigger files: WickTrim: 2.4 GB 0.0094, 2.7 GB 0.0047, 3.0 GB 0.0022; Xylolabs: 2.4 GB 0.0119, 2.7 GB 0.0051, 3.0 GB 0.0022; before rounding: 2.4 GB 0.0124, 2.7 GB 0.0062, 3.0 GB 0.0029; netprojects: 2.4 GB 0.0217, 2.8 GB 0.0137, 3.1 GB 0.0043; JoaoZaokk: 2.7 GB 0.0147, 3.0 GB 0.0058; Me-Daniel: 2.7 GB 0.0055, 3.0 GB 0.0038; niruai: 2.7 GB 0.0230, 3.0 GB 0.0069; superbolt-labs: 2.7 GB 0.0153, 3.0 GB 0.0091; maternion: 2.8 GB 0.0100, 3.1 GB 0.0045; tenet-lab: 2.7 GB 0.0125; ISTA DASLab: no files for this model; Unsloth: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/dory2-average.svg)

More error means different answers, not always worse ones. [Here's our paper on why.](https://huggingface.co/spaces/MouseWurX/Different-is-not-worse)

<details>
<summary><b>More (on Wikipedia text, Xylolabs' files lead at 1.8, 2.1, 2.7 and 3.0 GB)</b></summary>

![Dory2.0 4B: error on Wikipedia text, lower is better, small files on the left and bigger ones on the right. Small files: WickTrim: 1.53 GB 0.1522, 1.65 GB 0.1065, 1.83 GB 0.0622, 2.05 GB 0.0328; Xylolabs: 1.83 GB 0.0577, 2.06 GB 0.0312; llama.cpp mix: 1.53 GB 0.4439, 1.72 GB 0.1550; before rounding: 1.53 GB 0.1759, 1.65 GB 0.1260, 1.83 GB 0.0819, 2.05 GB 0.0438; niruai: 1.72 GB 0.2753, 1.94 GB 0.1025, 2.11 GB 0.0825; HollowRose: 1.72 GB 0.5251; netprojects: 1.83 GB 0.1489; JoaoZaokk: 2.18 GB 0.0926; superbolt-labs: 2.16 GB 0.1248. Bigger files: WickTrim: 2.4 GB 0.0134, 2.7 GB 0.0068, 3.0 GB 0.0031; Xylolabs: 2.4 GB 0.0146, 2.7 GB 0.0058, 3.0 GB 0.0025; before rounding: 2.4 GB 0.0168, 2.7 GB 0.0084, 3.0 GB 0.0040; netprojects: 2.4 GB 0.0289, 2.8 GB 0.0186, 3.1 GB 0.0059; JoaoZaokk: 2.7 GB 0.0215, 3.0 GB 0.0084; Me-Daniel: 2.7 GB 0.0071, 3.0 GB 0.0054; niruai: 2.7 GB 0.0315, 3.0 GB 0.0089; superbolt-labs: 2.7 GB 0.0213, 3.0 GB 0.0128; maternion: 2.8 GB 0.0138, 3.1 GB 0.0065; tenet-lab: 2.7 GB 0.0162; ISTA DASLab: no files for this model; Unsloth: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/dory2-wiki.svg)

![Dory2.0 4B: error on code, lower is better, small files on the left and bigger ones on the right. Small files: WickTrim: 1.53 GB 0.1089, 1.65 GB 0.0777, 1.83 GB 0.0456, 2.05 GB 0.0248; Xylolabs: 1.83 GB 0.0564, 2.06 GB 0.0305; llama.cpp mix: 1.53 GB 0.3319, 1.72 GB 0.1215; before rounding: 1.53 GB 0.1316, 1.65 GB 0.0903, 1.83 GB 0.0616, 2.05 GB 0.0337; niruai: 1.72 GB 0.2250, 1.94 GB 0.0846, 2.11 GB 0.0676; HollowRose: 1.72 GB 0.4371; netprojects: 1.83 GB 0.1283; JoaoZaokk: 2.18 GB 0.0637; superbolt-labs: 2.16 GB 0.0983. Bigger files: WickTrim: 2.4 GB 0.0104, 2.7 GB 0.0052, 3.0 GB 0.0024; Xylolabs: 2.4 GB 0.0141, 2.7 GB 0.0060, 3.0 GB 0.0026; before rounding: 2.4 GB 0.0134, 2.7 GB 0.0067, 3.0 GB 0.0031; netprojects: 2.4 GB 0.0242, 2.8 GB 0.0151, 3.1 GB 0.0047; JoaoZaokk: 2.7 GB 0.0156, 3.0 GB 0.0059; Me-Daniel: 2.7 GB 0.0058, 3.0 GB 0.0041; niruai: 2.7 GB 0.0249, 3.0 GB 0.0074; superbolt-labs: 2.7 GB 0.0174, 3.0 GB 0.0101; maternion: 2.8 GB 0.0110, 3.1 GB 0.0048; tenet-lab: 2.7 GB 0.0141; ISTA DASLab: no files for this model; Unsloth: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/dory2-code.svg)

![Dory2.0 4B: error on medicine, lower is better, small files on the left and bigger ones on the right. Small files: WickTrim: 1.53 GB 0.1057, 1.65 GB 0.0718, 1.83 GB 0.0413, 2.05 GB 0.0224; Xylolabs: 1.83 GB 0.0540, 2.06 GB 0.0277; llama.cpp mix: 1.53 GB 0.3618, 1.72 GB 0.1159; before rounding: 1.53 GB 0.1336, 1.65 GB 0.0913, 1.83 GB 0.0613, 2.05 GB 0.0332; niruai: 1.72 GB 0.2187, 1.94 GB 0.0854, 2.11 GB 0.0668; HollowRose: 1.72 GB 0.4272; netprojects: 1.83 GB 0.1237; JoaoZaokk: 2.18 GB 0.0673; superbolt-labs: 2.16 GB 0.0888. Bigger files: WickTrim: 2.4 GB 0.0091, 2.7 GB 0.0046, 3.0 GB 0.0021; Xylolabs: 2.4 GB 0.0123, 2.7 GB 0.0054, 3.0 GB 0.0024; before rounding: 2.4 GB 0.0126, 2.7 GB 0.0062, 3.0 GB 0.0029; netprojects: 2.4 GB 0.0228, 2.8 GB 0.0138, 3.1 GB 0.0044; JoaoZaokk: 2.7 GB 0.0151, 3.0 GB 0.0060; Me-Daniel: 2.7 GB 0.0061, 3.0 GB 0.0039; niruai: 2.7 GB 0.0233, 3.0 GB 0.0073; superbolt-labs: 2.7 GB 0.0152, 3.0 GB 0.0092; maternion: 2.8 GB 0.0107, 3.1 GB 0.0048; tenet-lab: 2.7 GB 0.0128; ISTA DASLab: no files for this model; Unsloth: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/dory2-medicine.svg)

![Dory2.0 4B: error on science and engineering, lower is better, small files on the left and bigger ones on the right. Small files: WickTrim: 1.53 GB 0.1134, 1.65 GB 0.0797, 1.83 GB 0.0437, 2.05 GB 0.0234; Xylolabs: 1.83 GB 0.0556, 2.06 GB 0.0288; llama.cpp mix: 1.53 GB 0.3521, 1.72 GB 0.1196; before rounding: 1.53 GB 0.1369, 1.65 GB 0.0960, 1.83 GB 0.0595, 2.05 GB 0.0329; niruai: 1.72 GB 0.2234, 1.94 GB 0.0850, 2.11 GB 0.0672; HollowRose: 1.72 GB 0.4254; netprojects: 1.83 GB 0.1255; JoaoZaokk: 2.18 GB 0.0681; superbolt-labs: 2.16 GB 0.0949. Bigger files: WickTrim: 2.4 GB 0.0099, 2.7 GB 0.0052, 3.0 GB 0.0023; Xylolabs: 2.4 GB 0.0123, 2.7 GB 0.0057, 3.0 GB 0.0024; before rounding: 2.4 GB 0.0130, 2.7 GB 0.0066, 3.0 GB 0.0029; netprojects: 2.4 GB 0.0229, 2.8 GB 0.0143, 3.1 GB 0.0045; JoaoZaokk: 2.7 GB 0.0158, 3.0 GB 0.0062; Me-Daniel: 2.7 GB 0.0064, 3.0 GB 0.0041; niruai: 2.7 GB 0.0240, 3.0 GB 0.0074; superbolt-labs: 2.7 GB 0.0160, 3.0 GB 0.0097; maternion: 2.8 GB 0.0110, 3.1 GB 0.0051; tenet-lab: 2.7 GB 0.0135; ISTA DASLab: no files for this model; Unsloth: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/dory2-science.svg)

![Dory2.0 4B: error on math, lower is better, small files on the left and bigger ones on the right. Small files: WickTrim: 1.53 GB 0.0839, 1.65 GB 0.0584, 1.83 GB 0.0355, 2.05 GB 0.0184; Xylolabs: 1.83 GB 0.0449, 2.06 GB 0.0240; llama.cpp mix: 1.53 GB 0.2810, 1.72 GB 0.0948; before rounding: 1.53 GB 0.1041, 1.65 GB 0.0734, 1.83 GB 0.0502, 2.05 GB 0.0281; niruai: 1.72 GB 0.1867, 1.94 GB 0.0730, 2.11 GB 0.0569; HollowRose: 1.72 GB 0.3372; netprojects: 1.83 GB 0.1064; JoaoZaokk: 2.18 GB 0.0503; superbolt-labs: 2.16 GB 0.0729. Bigger files: WickTrim: 2.4 GB 0.0078, 2.7 GB 0.0040, 3.0 GB 0.0019; Xylolabs: 2.4 GB 0.0114, 2.7 GB 0.0047, 3.0 GB 0.0020; before rounding: 2.4 GB 0.0109, 2.7 GB 0.0057, 3.0 GB 0.0026; netprojects: 2.4 GB 0.0190, 2.8 GB 0.0121, 3.1 GB 0.0037; JoaoZaokk: 2.7 GB 0.0125, 3.0 GB 0.0050; Me-Daniel: 2.7 GB 0.0050, 3.0 GB 0.0034; niruai: 2.7 GB 0.0200, 3.0 GB 0.0061; superbolt-labs: 2.7 GB 0.0135, 3.0 GB 0.0076; maternion: 2.8 GB 0.0083, 3.1 GB 0.0039; tenet-lab: 2.7 GB 0.0106; ISTA DASLab: no files for this model; Unsloth: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/dory2-math.svg)

![Dory2.0 4B: error on tool calls, lower is better, small files on the left and bigger ones on the right. Small files: WickTrim: 1.53 GB 0.0568, 1.65 GB 0.0401, 1.83 GB 0.0237, 2.05 GB 0.0122; Xylolabs: 1.83 GB 0.0274, 2.06 GB 0.0157; llama.cpp mix: 1.53 GB 0.1910, 1.72 GB 0.0695; before rounding: 1.53 GB 0.0779, 1.65 GB 0.0535, 1.83 GB 0.0349, 2.05 GB 0.0184; niruai: 1.72 GB 0.1195, 1.94 GB 0.0495, 2.11 GB 0.0395; HollowRose: 1.72 GB 0.2341; netprojects: 1.83 GB 0.0700; JoaoZaokk: 2.18 GB 0.0324; superbolt-labs: 2.16 GB 0.0446. Bigger files: WickTrim: 2.4 GB 0.0057, 2.7 GB 0.0025, 3.0 GB 0.0012; Xylolabs: 2.4 GB 0.0068, 2.7 GB 0.0028, 3.0 GB 0.0013; before rounding: 2.4 GB 0.0081, 2.7 GB 0.0037, 3.0 GB 0.0019; netprojects: 2.4 GB 0.0124, 2.8 GB 0.0081, 3.1 GB 0.0024; JoaoZaokk: 2.7 GB 0.0077, 3.0 GB 0.0032; Me-Daniel: 2.7 GB 0.0025, 3.0 GB 0.0022; niruai: 2.7 GB 0.0141, 3.0 GB 0.0042; superbolt-labs: 2.7 GB 0.0087, 3.0 GB 0.0052; maternion: 2.8 GB 0.0054, 3.1 GB 0.0022; tenet-lab: 2.7 GB 0.0078; ISTA DASLab: no files for this model; Unsloth: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/dory2-tools.svg)

</details>

## How good is the original model?

**These are NVIDIA's own numbers for its original, full-size model; no independent benchmark maker has scored this model yet. They are not our files' scores.** We haven't run these tests on our files. The error numbers above show how far each of ours strays from the original.

![NVIDIA's own numbers; no independent benchmark maker has scored this model yet. Scores of the original models, not our files. Dory2 4B: maths level with models up to nine times its size. Contest maths: Dory2, 4 loops 93.4, Qwen3.6 35B-A3B 92.1, Dory2, 2 loops 89.6, Gemma 4 26B-A4B 87, Qwen3.5 9B 86.5, Gemma 4 12B 82.3, Qwen3.5 4B 80.9. Olympiad maths: Dory2, 4 loops 82.8, Qwen3.6 35B-A3B 80.4, Dory2, 2 loops 76.6, Gemma 4 26B-A4B 76, Qwen3.5 9B 70.7, Gemma 4 12B 65.6, Qwen3.5 4B 65.5. Reading long documents: Dory2, 4 loops 73, Dory2, 2 loops 69.2, Qwen3.6 35B-A3B 68.5, Qwen3.5 9B 68.4, Qwen3.5 4B 64.7, Gemma 4 26B-A4B 64.6, Gemma 4 12B 58.9. Following instructions: Gemma 4 26B-A4B 77.9, Dory2, 4 loops 76, Gemma 4 12B 73.4, Dory2, 2 loops 72.7, Qwen3.5 9B 58.9, Qwen3.6 35B-A3B 57.4, Qwen3.5 4B 53.8. Fixing real bugs: Qwen3.6 35B-A3B 69.9, Dory2, 4 loops 65.5, Dory2, 2 loops 61.5, Qwen3.5 9B 61, Gemma 4 26B-A4B 57.5, Qwen3.5 4B 54.7, Gemma 4 12B 47.3. Using a terminal: Qwen3.6 35B-A3B 43.4, Gemma 4 26B-A4B 35.1, Dory2, 4 loops 30.1, Dory2, 2 loops 25.8, Gemma 4 12B 24.6, Qwen3.5 9B 24.2, Qwen3.5 4B 14.9. Contest coding: Gemma 4 26B-A4B 79.9, Qwen3.6 35B-A3B 79.3, Dory2, 4 loops 77.4, Gemma 4 12B 76.2, Dory2, 2 loops 72.8, Qwen3.5 9B 66.5, Qwen3.5 4B 56.7. Science coding: Gemma 4 26B-A4B 40.3, Gemma 4 12B 37.9, Qwen3.6 35B-A3B 37.2, Dory2, 4 loops 35.2, Dory2, 2 loops 32.4, Qwen3.5 9B 28.2, Qwen3.5 4B 25.8. Science questions: Qwen3.6 35B-A3B 85.4, Qwen3.5 9B 80.9, Gemma 4 26B-A4B 80.4, Qwen3.5 4B 77.7, Dory2, 4 loops 75.6, Gemma 4 12B 73.4, Dory2, 2 loops 72.5. Very hard questions: Qwen3.6 35B-A3B 19.2, Gemma 4 26B-A4B 17.8, Dory2, 4 loops 15.8, Qwen3.5 9B 15.4, Gemma 4 12B 13.7, Dory2, 2 loops 13.7, Qwen3.5 4B 11.3. Banking support jobs: Dory2, 4 loops 19.7, Dory2, 2 loops 18.4, Gemma 4 26B-A4B 13.7, Qwen3.6 35B-A3B 9.5, Gemma 4 12B 8.6, Qwen3.5 9B 7.2, Qwen3.5 4B 5. Office work: Qwen3.6 35B-A3B 987, Dory2, 4 loops 943, Dory2, 2 loops 878, Gemma 4 26B-A4B 752, Gemma 4 12B 657, Qwen3.5 9B 546, Qwen3.5 4B 424.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-dory2.svg)

Source: [NVIDIA's model page](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), read 26 December 2026. We drew the chart.

We looked on Arena, Epoch AI and LiveBench on 26 December 2026, and none of them had scored it.

<details>
<summary><h2 id="how-do-i-run-it" style="display:inline">How do I run it?</h2></summary>

Dory2.0 is new, and ordinary llama.cpp can't open it yet. Two engines can:

- **[Lamplight](https://github.com/MouseWurX/lamplight/releases)**, our build of llama.cpp, from release 56 on. It's what we tested with.
- **NVIDIA's own llama.cpp branch**, until [their pull request](https://github.com/ggml-org/llama.cpp/pull/32766) is accepted. [Their page](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) says how to build it. Ours keeps the layout of NVIDIA's own GGUF, so it should open there too, but that is unproven in our lab, as we have yet to test.

With either one:

    llama-server -m Wicked-Dory2.0-4B-2.4GB-IQ4_XS.gguf --jinja -ngl 99 -c 16384 --override-kv dory2.num_loops=int:2 --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0

**Loops:** this model runs its middle layers one to four times for every word. More loops think harder and run slower. NVIDIA recommends two, which is what the line above sets. Leave that part out and it runs four.

For quick answers without the thinking, add `--chat-template-kwargs '{"enable_thinking": false}'`.

**NVIDIA's recommended settings**

Temperature 1.0, top-p 0.95, two loops, as in the command above. Thinking is on unless you turn it off.

</details>

<details>
<summary><h2 id="can-it-see-pictures" style="display:inline">Can it see pictures?</h2></summary>

No. The model takes text only, so there is no vision file.

</details>

<details>
<summary><h2 id="is-it-as-good-as-other-peoples-files" style="display:inline">Is it as good as other people's files?</h2></summary>

**Our 2.4 GB file has less error on average than six of the eight other makers' files near 2.7 GB.** The two ahead of it are Xylolabs' Q4_K_M and Me-Daniel's.

<details>
<summary><b>Against Xylolabs and llama.cpp's recipe, size by size</b></summary>

Xylolabs' files were the closest to the original of the ones we knew about, so theirs are the ones we set out to beat. At 1.5 and 1.6 GB they have none, so there it's llama.cpp's own recipe:

- **1.5 GB (IQ2_S):** 68% less error than llama.cpp's own IQ2_S recipe (1.53 GB), on average. Ours is closer on all six, by 66% on Wikipedia up to 71% on medicine.
- **1.6 GB (IQ2_M):** 36% less error than llama.cpp's own IQ3_XXS recipe (1.72 GB), on average. Ours is closer on all six, by 31% on Wikipedia up to 42% on tool calls.
- **1.8 GB (IQ3_XXS):** 15% less error than Xylolabs' IQ3_XXS, which is the same size, on average. Theirs is closer on Wikipedia (ours has 8% more error). Ours is closer on the rest, by up to 24% on medicine.
- **2.1 GB (IQ3_M):** 15% less error than Xylolabs' IQ3_M, which is the same size, on average. Theirs is closer on Wikipedia (ours has 5% more error). Ours is closer on the rest, by up to 23% on math.
- **2.4 GB (IQ4_XS):** 21% less error than Xylolabs' IQ4_XS, which is the same size, on average. Ours is closer on all six, by 8% on Wikipedia up to 32% on math.
- **2.7 GB (Q4_K_M):** 7% less error than Xylolabs' Q4_K_M, which is the same size, on average. Theirs is closer on Wikipedia (ours has 17% more error). Ours is closer on the rest, by up to 14% on math.
- **3.0 GB (Q5_K_M):** 2% less error than Xylolabs' Q5_K_M, which is the same size, on average. Theirs is closer on Wikipedia (ours has 26% more error). Ours is closer on the rest, by up to 15% on tool calls.

</details>

<details>
<summary><b>Against eight more makers</b></summary>

We also scored 25 files near these sizes from eight more makers: [HollowRose](https://huggingface.co/HollowRose/Dory2.0-4B-GGUF), [JoaoZaokk](https://huggingface.co/JoaoZaokk/NVIDIA-Nemotron-Labs-Dory2.0-4B-LoopSafe-GGUF), [maternion](https://huggingface.co/maternion/Nemotron-Labs-Dory2.0-4B-GGUF), [Me-Daniel](https://huggingface.co/Me-Daniel/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), [netprojects](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-GGUF), [niruai](https://huggingface.co/niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), [superbolt-labs](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF), [tenet-lab](https://huggingface.co/tenet-lab/Tenet-NVIDIA-Nemotron-Labs-Dory2.0-4B-LoopSafe-CKA-GGUF). On average, ours has less error than every one of them near its size.

- **Near 1.6 GB:** the closest is niruai's Q2_K (1.72 GB), with 2.9 times the error of ours. The other one has 5.5 times the error of ours.
- **Near 1.8 GB:** the closest is niruai's IQ3_S (1.94 GB), with 1.9 times the error of ours. The other three have 2.1 to 4.1 times the error of ours.
- **Near 2.1 GB:** the closest is JoaoZaokk's V3-2p0GB (2.18 GB), with 2.8 times the error of ours. The other four have 2.8 to 5.5 times the error of ours.
- **Near 2.4 GB:** the only one is netprojects' IQ4_XS (2.40 GB), with 2.3 times the error of ours.
- **Near 2.7 GB:** the closest is Me-Daniel's Q4_K_M (2.69 GB), with 16% more error than ours. On tool calls the two are level. The other six have 2.1 to 4.9 times the error of ours.
- **Near 3.0 GB:** the closest is Me-Daniel's Q5_K_M (2.98 GB), with 1.8 times the error of ours. The other five have 2.0 to 4.2 times the error of ours.

Some of these makers tune or test their files at three or four loops. We scored everyone's at two, the number NVIDIA recommends to start with. More people publish this model than this, and we haven't scored everyone. We found no files from Unsloth or ISTA DASLab.

</details>

</details>

<details>
<summary><h2 id="how-does-it-do-on-real-jobs" style="display:inline">How does it do on real jobs?</h2></summary>

We keep 151 jobs of our own out of all our planning, rounding and training: code in seven languages, security fixes, Lean proofs, medicine, science, shell, office work and puzzles. A program checks every answer, and code and proofs are run in a locked-down sandbox. We count the 147 that could be scored for every model we've tried.

| file | jobs passed, average of three rounds | the rounds | answers that ran out of words |
|---|---|---|---|
| **3.0GB-Q5_K_M** | 61.3 of 147 | 64, 59, 61 | 12 of 453 |
| **2.4GB-IQ4_XS** | 62.0 of 147 | 62, 65, 59 | 18 of 453 |
| **1.5GB-IQ2_S** | 51.7 of 147 | 52, 54, 49 | 28 of 453 |
| our other four sizes | not measured yet | | |

**Beside our other models,** against the graphics memory each file needs:

![Jobs passed out of 147 against graphics memory for the file. Dory2 1.5 GB, thinking off: 51.7 jobs, 1.4 GB; Dory2 2.4 GB, thinking off: 62 jobs, 2.2 GB; Dory2 3.0 GB, thinking off: 61.3 jobs, 2.8 GB; Cascade 3 14.3 GB, thinking off: 68 jobs, 13.9 GB, or 2 GB with its experts in ordinary memory; Glimmer 10.7 GB, thinking low: 124 jobs, 10.1 GB; Qwen 4 24.1 GB, thinking off: 105 jobs, 12.3 GB, or 2 GB with its experts in ordinary memory; Mistral 5 Nano 27.3 GB, thinking low: 123 jobs, 27 GB, or 2.7 GB with its experts in ordinary memory; Hy4.1 73.3 GB, thinking off: 108 jobs, 37.5 GB, or 5.1 GB with its experts in ordinary memory.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/jobs-memory.svg)

The more tokens a model writes for a job, the longer you wait for it.

![Tokens written per job, thinking included. Glimmer 10.7 GB 603; Cascade 3 14.3 GB 992; Dory2 3.0 GB 1,097; Dory2 2.4 GB 1,190; Dory2 1.5 GB 1,403; Mistral 5 Nano 27.3 GB 1,418.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/tokens-per-job.svg)

<details>
<summary><b>How they compare, and our other models' scores</b></summary>

Two loops, thinking off. The 2.4 and 3.0 GB files are level. The 1.5 GB file passes about 10 fewer, mostly in Python, shell, security and web pages. All three do well on facts, medicine, science and simple Python, and pass almost nothing in C++, Rust, Java, security fixes and proofs.

NVIDIA's full-size model has only been scored on 61 of the jobs. There it passed 37.7, against 37.7 for our 3.0 GB file and 37.0 for the 2.4 GB one. Those are the easier kinds to check, with no code and no proofs in them.

**The same jobs on our other models:** with thinking on low, [Mistral 5 Nano](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF#how-does-it-do-on-real-jobs) and [Glimmer](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF#how-does-it-do-on-real-jobs). With thinking off, [Hy4.1](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF#how-does-it-do-on-real-jobs), [Qwen 4](https://huggingface.co/MouseWurX/Wicked-Qwen4-35B-A3B-GGUF#how-does-it-do-on-real-jobs) and [Cascade](https://huggingface.co/MouseWurX/Wicked-Cascade3-30B-A3B-GGUF#how-does-it-do-on-real-jobs). Thinking can change a score, so compare only models that ran the same way.

</details>

</details>

<details>
<summary><h2 id="does-it-get-stuck-repeating-itself" style="display:inline">Does it get stuck repeating itself?</h2></summary>

The smaller the file, the more likely it is to get stuck repeating itself or to call a tool wrongly. So we asked every small file, Xylolabs' 1.83 GB file and the full model the same 100 things:

<details>
<summary><b>The results, file by file</b></summary>

| file | short questions right | tool calls right | long answers that got stuck |
|---|---|---|---|
| the full model, 8.2 GB | 12 of 12 | 46 of 48 | 0 of 40 |
| ours, 2.1 GB | 12 of 12 | 46 of 48 | 0 of 40 |
| ours, 1.8 GB | 12 of 12 | 46 of 48 | 0 of 40 |
| ours, 1.6 GB | 12 of 12 | 45 of 48 | 0 of 40 |
| ours, 1.5 GB | 12 of 12 | 45 of 48 | 0 of 40 |
| Xylolabs, 1.8 GB | 12 of 12 | 44 of 48 | 0 of 40 |

Each tool call had four tools to pick from, and had to name the right one with the right values. All at two loops, always taking the likeliest word. Our three bigger files only got the 12 short questions, and had them all right.

</details>

In our real jobs, with thinking off, some answers did get stuck: 7 of 453 from the 3.0 GB file, 12 of 453 from the 2.4 GB one and 22 of 453 from the 1.5 GB one.

</details>

<details>
<summary><h2 id="how-fast-is-it" style="display:inline">How fast is it?</h2></summary>

**On a home card:** the 1.5 GB file, on a desktop with a 16 GB RTX 5070 Ti, a Ryzen 9800X3D and 32 GB of ordinary memory, on Windows, with Lamplight 59 and no guessing ahead, in tokens a second:

| task | CUDA, two loops | CUDA, four loops | Vulkan, four loops |
|---|---|---|---|
| writing code | 149 | 90 | 61 |
| writing an explanation | 141 | 86 | 62 |
| writing a summary | 145 | 88 | 65 |
| writing after a 28K prompt | 122 | 75 | 56 |
| reading a 4.5K prompt | 5,170 | 3,100 | 2,150 |
| reading a 28K prompt | 4,910 | 2,950 | 1,690 |

- **How we ran it:** December 29, 2026, one chat, a warm-up and then two counted runs. [GUPPI](https://github.com/MouseWurX/lamplight#what-is-guppi), Lamplight's automatic setup, chose the settings. On CUDA there was room for a 262K chat.
- **Two loops on Vulkan** has no number yet. In Lamplight 59 the chat memory overfills the card there and slows it down. We're fixing that, so use four loops or CUDA until then.

With the chat included, the 1.5 GB file filled this much graphics memory in our earlier runs:

| chat length | loops | graphics memory |
|---|---|---|
| 8K | 2 | 2.2 GB |
| 32K | 2 | 3.2 GB |
| 32K | 4 | 4.0 GB |
| 131K | 2 | 6.9 GB |
| 262K | 2 | 13.5 GB |

We haven't timed our other sizes on that card.

All our speeds are on [Lamplight](https://github.com/MouseWurX/lamplight), our build of llama.cpp. Other engines will differ. Test the files on yours if you like, and [share your numbers](#can-you-tell-us-how-it-went).

<details>
<summary><b>Every size, on a rented A40</b></summary>

Writing speed in tokens a second, on a rented NVIDIA A40, at four loops. Two loops, which NVIDIA recommends, is faster.

| file | ours |
|---|---|
| **1.5GB-IQ2_S** | 60 |
| **1.6GB-IQ2_M** | 59 |
| **1.8GB-IQ3_XXS** | 58 |
| **2.1GB-IQ3_M** | 57 |
| **2.4GB-IQ4_XS** | 56 |
| **2.7GB-Q4_K_M** | 52 |
| **3.0GB-Q5_K_M** | 50 |

Xylolabs' files wrote at about the same speed, or a little slower.

</details>

</details>

<details>
<summary><h2 id="what-is-not-checked-yet" style="display:inline">What is not checked yet?</h2></summary>

- Real jobs, for the 1.6, 1.8, 2.1 and 2.7 GB files, and for the full-size original on code and proofs.
- Tool calls and long answers, for the three biggest files.
- How often the three biggest files pick the full model's next word.
- Speed and memory on home cards, for every size but 1.5 GB.
- Error in long chats, and at any other number of loops than two.
- Error and speed in engines other than Lamplight, our build of llama.cpp.

</details>

<details>
<summary><h2 id="can-i-check-this-or-make-my-own" style="display:inline">Can I check this, or make my own?</h2></summary>

Yes. The [WickTrim repo](https://github.com/MouseWurX/WickTrim) has [the code](https://github.com/MouseWurX/WickTrim/tree/main/src/wicktrim/scripts) and [a guide to checking our work](https://github.com/MouseWurX/WickTrim/blob/main/docs/reproduce.md). The exact plan is in this page's `plans` folder: one line for every part of the model, with the size it got.

**Our measurements of this model are a dataset of their own:** [Dory2.0-4B-Quantization-Sweep](https://huggingface.co/datasets/MouseWurX/Dory2.0-4B-Quantization-Sweep). It has 12,632 real tests of one part shrunk at a time, 214 whole mixes, and the importance matrix. Use it to plan your own files.

</details>

<details>
<summary><h2 id="how-does-it-work" style="display:inline">How does it work?</h2></summary>

Some parts of a model matter more than others. For this one we tested every part at every size it can take, 12,632 tests in all, each on six kinds of text. That shows which parts can be squeezed hard and which can't. We made the plan from those tests, then searched for a better way to round the numbers. Nothing is cut out and nothing is retrained.

</details>

<details>
<summary><h2 id="which-papers-is-this-built-on" style="display:inline">Which papers is this built on?</h2></summary>

**The original model**

- **One Model to Loop Them All: Elastic Latent Recurrence for Language Models** (Faisal Ladhak and others, 2026; [arXiv 2610.12582](https://arxiv.org/abs/2610.12582)). It explains the loops.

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

- **Comment here:** [start a discussion on this page](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF/discussions/new), or [read what others said](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF/discussions). You need a free Hugging Face account.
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
<summary><b>Every maker's files we've scored, in one table</b></summary>

Error here is the mean KL divergence from NVIDIA's full BF16 file, at two loops. The text is 24 pieces of each kind and 60 of tool calls, 134,876 scored words in all, in Dory2.0's own chat format. No plan, no choice between plans and no rounding of ours ever read it.

| file | download | average | Wikipedia | code | medicine | science and engineering | math | tool calls |
|---|---|---|---|---|---|---|---|---|
| **ours, IQ2_S** | 1.53 GB | 0.1035 | 0.1522 | 0.1089 | 0.1057 | 0.1134 | 0.0839 | 0.0568 |
| ours, IQ2_S, before our rounding (not published) | 1.53 GB | 0.1267 | 0.1759 | 0.1316 | 0.1336 | 0.1369 | 0.1041 | 0.0779 |
| llama.cpp's own IQ2_S recipe (not published) | 1.53 GB | 0.3270 | 0.4439 | 0.3319 | 0.3618 | 0.3521 | 0.2810 | 0.1910 |
| **ours, IQ2_M** | 1.65 GB | 0.0724 | 0.1065 | 0.0777 | 0.0718 | 0.0797 | 0.0584 | 0.0401 |
| ours, IQ2_M, before our rounding (not published) | 1.65 GB | 0.0884 | 0.1260 | 0.0903 | 0.0913 | 0.0960 | 0.0734 | 0.0535 |
| llama.cpp's own IQ3_XXS recipe (not published) | 1.72 GB | 0.1127 | 0.1550 | 0.1215 | 0.1159 | 0.1196 | 0.0948 | 0.0695 |
| niruai Q2_K | 1.72 GB | 0.2081 | 0.2753 | 0.2250 | 0.2187 | 0.2234 | 0.1867 | 0.1195 |
| HollowRose Q2_K | 1.72 GB | 0.3977 | 0.5251 | 0.4371 | 0.4272 | 0.4254 | 0.3372 | 0.2341 |
| **ours, IQ3_XXS** | 1.83 GB | 0.0420 | 0.0622 | 0.0456 | 0.0413 | 0.0437 | 0.0355 | 0.0237 |
| Xylolabs IQ3_XXS | 1.83 GB | 0.0493 | 0.0577 | 0.0564 | 0.0540 | 0.0556 | 0.0449 | 0.0274 |
| ours, IQ3_XXS, before our rounding (not published) | 1.83 GB | 0.0582 | 0.0819 | 0.0616 | 0.0613 | 0.0595 | 0.0502 | 0.0349 |
| netprojects IQ3_XXS | 1.83 GB | 0.1171 | 0.1489 | 0.1283 | 0.1237 | 0.1255 | 0.1064 | 0.0700 |
| netprojects Q2_K | 1.85 GB | 0.1716 | 0.2312 | 0.1876 | 0.1788 | 0.1786 | 0.1559 | 0.0973 |
| niruai IQ3_XS | 1.92 GB | 0.0880 | 0.1133 | 0.0942 | 0.0924 | 0.0942 | 0.0787 | 0.0551 |
| niruai IQ3_S | 1.94 GB | 0.0800 | 0.1025 | 0.0846 | 0.0854 | 0.0850 | 0.0730 | 0.0495 |
| **ours, IQ3_M** | 2.05 GB | 0.0223 | 0.0328 | 0.0248 | 0.0224 | 0.0234 | 0.0184 | 0.0122 |
| ours, IQ3_M, before our rounding (not published) | 2.05 GB | 0.0317 | 0.0438 | 0.0337 | 0.0332 | 0.0329 | 0.0281 | 0.0184 |
| Xylolabs IQ3_M | 2.06 GB | 0.0263 | 0.0312 | 0.0305 | 0.0277 | 0.0288 | 0.0240 | 0.0157 |
| superbolt-labs IQ2_M | 2.06 GB | 0.1230 | 0.1787 | 0.1314 | 0.1266 | 0.1325 | 0.1048 | 0.0640 |
| superbolt-labs Q2_K_XL | 2.10 GB | 0.1204 | 0.1724 | 0.1343 | 0.1205 | 0.1255 | 0.1036 | 0.0663 |
| niruai IQ3_M | 2.11 GB | 0.0634 | 0.0825 | 0.0676 | 0.0668 | 0.0672 | 0.0569 | 0.0395 |
| superbolt-labs IQ3_XXS | 2.16 GB | 0.0874 | 0.1248 | 0.0983 | 0.0888 | 0.0949 | 0.0729 | 0.0446 |
| JoaoZaokk V3-2p0GB | 2.18 GB | 0.0624 | 0.0926 | 0.0637 | 0.0673 | 0.0681 | 0.0503 | 0.0324 |
| **ours, IQ4_XS** | 2.40 GB | 0.0094 | 0.0134 | 0.0104 | 0.0091 | 0.0099 | 0.0078 | 0.0057 |
| Xylolabs IQ4_XS | 2.40 GB | 0.0119 | 0.0146 | 0.0141 | 0.0123 | 0.0123 | 0.0114 | 0.0068 |
| ours, IQ4_XS, before our rounding (not published) | 2.40 GB | 0.0124 | 0.0168 | 0.0134 | 0.0126 | 0.0130 | 0.0109 | 0.0081 |
| netprojects IQ4_XS | 2.40 GB | 0.0217 | 0.0289 | 0.0242 | 0.0228 | 0.0229 | 0.0190 | 0.0124 |
| JoaoZaokk V3-2p4GB | 2.68 GB | 0.0147 | 0.0215 | 0.0156 | 0.0151 | 0.0158 | 0.0125 | 0.0077 |
| Me-Daniel Q4_K_M | 2.69 GB | 0.0055 | 0.0071 | 0.0058 | 0.0061 | 0.0064 | 0.0050 | 0.0025 |
| **ours, Q4_K_M** | 2.69 GB | 0.0047 | 0.0068 | 0.0052 | 0.0046 | 0.0052 | 0.0040 | 0.0025 |
| Xylolabs Q4_K_M | 2.69 GB | 0.0051 | 0.0058 | 0.0060 | 0.0054 | 0.0057 | 0.0047 | 0.0028 |
| ours, Q4_K_M, before our rounding (not published) | 2.69 GB | 0.0062 | 0.0084 | 0.0067 | 0.0062 | 0.0066 | 0.0057 | 0.0037 |
| niruai Q4_K_M | 2.69 GB | 0.0230 | 0.0315 | 0.0249 | 0.0233 | 0.0240 | 0.0200 | 0.0141 |
| superbolt-labs IQ4_XS | 2.70 GB | 0.0153 | 0.0213 | 0.0174 | 0.0152 | 0.0160 | 0.0135 | 0.0087 |
| tenet-lab Q4_K_M | 2.72 GB | 0.0125 | 0.0162 | 0.0141 | 0.0128 | 0.0135 | 0.0106 | 0.0078 |
| maternion Q4_K_M | 2.76 GB | 0.0100 | 0.0138 | 0.0110 | 0.0107 | 0.0110 | 0.0083 | 0.0054 |
| netprojects Q4_K_M | 2.78 GB | 0.0137 | 0.0186 | 0.0151 | 0.0138 | 0.0143 | 0.0121 | 0.0081 |
| Me-Daniel Q5_K_M | 2.98 GB | 0.0038 | 0.0054 | 0.0041 | 0.0039 | 0.0041 | 0.0034 | 0.0022 |
| JoaoZaokk V3-2p8GB | 3.01 GB | 0.0058 | 0.0084 | 0.0059 | 0.0060 | 0.0062 | 0.0050 | 0.0032 |
| superbolt-labs Q4_K_XL | 3.02 GB | 0.0091 | 0.0128 | 0.0101 | 0.0092 | 0.0097 | 0.0076 | 0.0052 |
| **ours, Q5_K_M** | 3.03 GB | 0.0022 | 0.0031 | 0.0024 | 0.0021 | 0.0023 | 0.0019 | 0.0012 |
| Xylolabs Q5_K_M | 3.03 GB | 0.0022 | 0.0025 | 0.0026 | 0.0024 | 0.0024 | 0.0020 | 0.0013 |
| ours, Q5_K_M, before our rounding (not published) | 3.03 GB | 0.0029 | 0.0040 | 0.0031 | 0.0029 | 0.0029 | 0.0026 | 0.0019 |
| niruai Q5_K_M | 3.03 GB | 0.0069 | 0.0089 | 0.0074 | 0.0073 | 0.0074 | 0.0061 | 0.0042 |
| maternion Q5_K_S | 3.08 GB | 0.0045 | 0.0065 | 0.0048 | 0.0048 | 0.0051 | 0.0039 | 0.0022 |
| netprojects Q5_K_M | 3.09 GB | 0.0043 | 0.0059 | 0.0047 | 0.0044 | 0.0045 | 0.0037 | 0.0024 |

</details>

<details>
<summary><b>Xylolabs' own error numbers</b></summary>

Xylolabs also publish [their own error numbers](https://huggingface.co/Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF). They used other text, so don't compare them with ours:

![Dory2.0 4B: Xylolabs' own error numbers, on their test. IQ3_XXS, 1.83 GB: 0.0754; IQ3_M, 2.05 GB: 0.0402; Q3_K_M, 2.29 GB: 0.0226; IQ4_XS, 2.40 GB: 0.0190; Q4_K_M, 2.69 GB: 0.0082; Q5_K_M, 3.03 GB: 0.0038; Q6_K, 3.39 GB: 0.0022; Q8_0, 4.39 GB: 0.0010.](graphs/dory2-xylolabs-own.png)

</details>

<details>
<summary><b>How we made and measured them</b></summary>

- **What our rounding did:** it took 24% to 25% off the error of the same plan with ordinary rounding at 2.4 GB and up, and 18% to 29% at the smaller sizes. We also made a 1.29 GB file, but didn't publish it.
- **Quick questions:** 12 short questions with one right answer, two loops, thinking off. The full model got 12 of 12 right. Ours: IQ4_XS 12 of 12; Q4_K_M 12 of 12; Q5_K_M 12 of 12. None got stuck repeating itself. The smaller files had these 12 too, with 48 tool calls and 40 long answers; the table further up has the results.

- **How the plans were chosen:** from the 12,632 single tests plus 214 whole mixed versions of the model. We then read a few candidate plans whole and kept the best at each size. Before our rounding, our plans at 2.4, 2.7 and 3.0 GB had 4%, 23% and 31% more error than Xylolabs' finished files, and at 1.8 and 2.1 GB 18% more and 20% more. The rounding turned that round on average, but not on Wikipedia text at 1.8, 2.1, 2.7 and 3.0 GB.
- **What keeps ordinary rounding:** the word table, the output layer, the few parts that steer the loop, and the weights whose types our rounding can't do yet: 2% to 4% of them at 2.4 GB and up, 0.7% at 1.5 GB, 1.1% at 1.6 GB, 1.5% at 1.8 GB, 2.0% at 2.1 GB.
- **Loops:** the plans and the rounding were made at two loops. Other loop counts are unproven in our lab, as we have yet to test.
- We measured on [Lamplight](https://github.com/MouseWurX/lamplight), our build of llama.cpp.

</details>

</details>

<details>
<summary><h2 id="checksums" style="display:inline">Checksums</h2></summary>

We renamed the three biggest files on 26 December 2026. Only the names changed, so a copy you already have is the same file. The first names were `Wicked-Nemotron-Labs-Dory2.0-4B-` and the type, and then for a short time they also had "Nvidia" after "4B".

| file | sha256 |
|---|---|
| 1.5GB-IQ2_S | `a013867f81efb4ff616717f2973e49d30e7b57acae621554af117f4a8d9e49c6` |
| 1.6GB-IQ2_M | `7938bfca745042383b9743e4b69f6fdeb9d786ad0f34547ced716c0200267573` |
| 1.8GB-IQ3_XXS | `f524d44cb72e654d83d6ba81829c456e4fed6f609ff336c474e4385f99e4c94a` |
| 2.1GB-IQ3_M | `816665012ff1551be05a5d58e48115f5644ca774781a9d7bf3c5cba4b6403eff` |
| IQ4_XS | `bdd5aae3441956ea0390fb9d43e4711a83a90ada505bbaeae2f010b919db50cf` |
| Q4_K_M | `495d2f3d10298e14d205b0118217460b32b32097b8027f6ae26a70f36af599f0` |
| Q5_K_M | `c38b1c1a4d3911fba7ed0af0bc718e9c036e9efad59cb811028088659dad8d56` |

</details>

## Licence and credit

Built on [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp). The papers behind these files have [a section of their own](#which-papers-is-this-built-on), and our report credits everyone.

The model is NVIDIA's, and all credit for what it knows and does is theirs. We aren't connected with NVIDIA. Licence: [OpenMDW-1.1](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF/blob/main/LICENSE), as NVIDIA's model. What we changed is in [NOTICE](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF/blob/main/NOTICE).

