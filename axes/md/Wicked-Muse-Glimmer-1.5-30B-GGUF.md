---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
tags: [muse-glimmer, gguf, wicktrim, imatrix, mixed-precision, llama.cpp]
pipeline_tag: text-generation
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
<a href="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-dense.svg" alt="Dense"></a>
<a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache--2.0-666666" alt="License"></a>
</p>

# Wicked Muse Glimmer 1.5 30B GGUF

### Trimming the wick lets it burn brighter with less

This is [Meta's 30B model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), made small enough to run at home. Shrinking a model always makes its answers a little different from the original's. WickTrim works to keep that difference small. It handles text, and [pictures too](#can-it-see-pictures) with one extra file.

Meta made the original model. This is our own version, not an official Meta release, and Meta doesn't endorse it.

**Release times**

| what | date and time (UTC) |
|---|---|
| Meta announced the original | December 18, 2026, 21:16 ([Meta's post](https://x.com/AIatMeta/status/2134035004175028414)) |
| Original's files on Hugging Face | December 18, 2026, 21:07 ([upload history](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/commits/main)) |
| Our first WickTrim file | December 22, 2026, 11:32 ([upload history](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF/commits/main)) |
| All our sizes up | December 24, 2026, 19:03, with better 10.7 and 11.5 GB files in place of the first ones |

Files can be uploaded before a page opens to everyone.

<!-- feedback-top -->
> **Tried it? Please tell us how it went.** Good or bad, your report helps make the next files better. [Here's how to reach us and how to help](#can-you-tell-us-how-it-went).
<!-- /feedback-top -->

<details>
<summary><h2 id="which-file-should-i-download" style="display:inline">Which file should I download?</h2></summary>

Pick the biggest one that fits your graphics card, with some room to spare for the chat itself.

How often each file picks the same next word as the full-size model:

| file | download | graphics memory it fills | Wikipedia | C code | other code |
|---|---|---|---|---|---|
| **10.7GB-IQ2_XXS**, new | 10.7 GB | 10.1 GB | 87.8% | 93.9% | 92.7% |
| **11.5GB-IQ3_XXS**, new | 11.5 GB | 10.9 GB | 89.6% | 94.6% | 93.6% |
| **14.1GB-Q3_K_M**, new | 14.1 GB | 13.3 GB | 93.3% | 96.6% | 95.7% |
| **15.3GB-IQ4_XS** | 15.3 GB | 14.5 GB | 94.4% | 96.5% | 95.7% |
| **16.9GB-Q4_K_M** | 16.9 GB | 16.2 GB | 95.8% | 97.5% | 96.9% |
| **19.8GB-Q5_K_M** | 19.8 GB | 18.9 GB | 97.4% | 98.5% | 98.1% |

![Where each file of Wicked Muse Glimmer 1.5 can sit. Graphics memory for the file alone: 10.7GB-IQ2_XXS 10.1 GB; 11.5GB-IQ3_XXS 10.9 GB; 14.1GB-Q3_K_M 13.3 GB; 15.3GB-IQ4_XS 14.5 GB; 16.9GB-Q4_K_M 16.2 GB; 19.8GB-Q5_K_M 18.9 GB.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/memory-glimmer.svg)

Everything but the word embeddings has to fit on the card to run at full speed, because this model has no experts to move into ordinary memory.

For a 12 GB card, start with the 10.7 GB file. For a 16 GB card, start with the 14.1 GB one. We worked that out from their sizes and haven't run them on those cards yet. At 14.1 and 15.3 GB other people's files can suit you better, and the comparison below says when.

<details>
<summary><b>Details</b></summary>

**Same next word** is how often our file's first choice for the next word is the same as the full-size model's. 100% would be a perfect copy. A different word isn't always a wrong one. The text is fresh: Wikipedia pages from April 2026, C code from three projects, and Python, Rust and TypeScript from three more.

**Graphics memory** is for the model alone. We worked it out from the file: the download without its word embeddings, which can stay in ordinary memory. The chat needs some room on top.

</details>

</details>

## How much error, and on what?

**Error**, in the charts below, is how far the small model strays from the full one when it picks its next word. Lower is better, and 0 would be a perfect copy.

![Glimmer 1.5 30B: error on Wikipedia text, lower is better. WickTrim: 10 GB 0.108, 11 GB 0.079, 13 GB 0.034, 14.5 GB 0.024, 16 GB 0.011, 18.5 GB 0.005; Xylolabs GSQ-RCO: 10 GB 0.118, 11 GB 0.085, 12 GB 0.056, 13 GB 0.031; ISTA DASLab: 8 GB 0.301, 9 GB 0.234, 10 GB 0.169, 11 GB 0.107; Unsloth: 10 GB 0.121, 11 GB 0.085, 12 GB 0.078, 13 GB 0.036, 14.5 GB 0.024, 18.5 GB 0.007; Xylolabs regular files: 11 GB 0.105, 12 GB 0.060, 13 GB 0.038, 14.5 GB 0.020, 16 GB 0.013, 18.5 GB 0.006; llama.cpp recipe: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-fresh-wiki.svg)

More error means different answers, not always worse ones. [Here's our paper on why.](https://huggingface.co/spaces/MouseWurX/Different-is-not-worse)

<details>
<summary><b>More (on Wikipedia text, some of Xylolabs' files are closer)</b></summary>

![Glimmer 1.5 30B: error on C code, lower is better. WickTrim: 10 GB 0.084, 11 GB 0.062, 13 GB 0.026, 14.5 GB 0.031, 16 GB 0.015, 18.5 GB 0.006; Xylolabs GSQ-RCO: 10 GB 0.117, 11 GB 0.093, 12 GB 0.066, 13 GB 0.035; ISTA DASLab: 8 GB 0.246, 9 GB 0.212, 10 GB 0.163, 11 GB 0.111; Unsloth: 10 GB 0.109, 11 GB 0.077, 12 GB 0.075, 13 GB 0.036, 14.5 GB 0.024, 18.5 GB 0.008; Xylolabs regular files: 11 GB 0.158, 12 GB 0.090, 13 GB 0.060, 14.5 GB 0.034, 16 GB 0.021, 18.5 GB 0.010; llama.cpp recipe: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-fresh-c.svg)

![Glimmer 1.5 30B: error on other code, lower is better. WickTrim: 10 GB 0.091, 11 GB 0.066, 13 GB 0.032, 14.5 GB 0.034, 16 GB 0.017, 18.5 GB 0.006; Xylolabs GSQ-RCO: 10 GB 0.130, 11 GB 0.101, 12 GB 0.067, 13 GB 0.038; ISTA DASLab: 8 GB 0.280, 9 GB 0.228, 10 GB 0.189, 11 GB 0.128; Unsloth: 10 GB 0.115, 11 GB 0.082, 12 GB 0.081, 13 GB 0.039, 14.5 GB 0.025, 18.5 GB 0.008; Xylolabs regular files: 11 GB 0.164, 12 GB 0.098, 13 GB 0.065, 14.5 GB 0.035, 16 GB 0.021, 18.5 GB 0.010; llama.cpp recipe: not scored on this text yet.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-fresh-other.svg)

These charts show every maker whose files we've scored, including the sizes where theirs beat ours. All of it is fresh text that our prices and our rounding never read. But we picked the three smallest files by these scores, and for the 10.7 and 11.5 GB ones we also chose the last scaling step by them. "Xylolabs other" is their regular files, with their own mix of llama.cpp's types. We called those llama.cpp's own files here until 24 December, and that was wrong.

</details>

## How good is the original model?

**These are Meta's original, full-size model's scores, from the benchmark makers. They are not our files' scores.** We haven't run these tests on our files. The error numbers above show how far each of ours strays from the original.

![Scores of the original models, not our files. Muse Glimmer 1.5 30B: strongest overall at its size. General ability: Mistral 5 Nano 157.43, Muse Glimmer 1.5 156.81, Inkling 2 Mini 150.96, Qwen4 35B-A3B 150.88, Qwen3.8 27B 150.7, Qwen3.6 27B 146.67, Gemma 4 31B 145.85, Qwen3.6 35B-A3B 143.91, Qwen3.5 35B-A3B 143.87, Gemma 4 26B-A4B 141.17. Real work, overall: Mistral 5 Nano 64.55, Muse Glimmer 1.5 61.18, Qwen4 35B-A3B 57.36, Inkling 2 Mini 52.9. Coding: Mistral 5 Nano 61.5, Muse Glimmer 1.5 55.6, Qwen4 35B-A3B 53.1, Inkling 2 Mini 46.4. Long jobs on its own: Mistral 5 Nano 39.5, Muse Glimmer 1.5 37, Qwen4 35B-A3B 24.7, Inkling 2 Mini 18.9. Research: Muse Glimmer 1.5 81.3, Qwen4 35B-A3B 77.5, Inkling 2 Mini 71.8, Mistral 5 Nano 68.4. Using a web browser: Mistral 5 Nano 58, Qwen4 35B-A3B 49.9, Muse Glimmer 1.5 48.4, Inkling 2 Mini 35.7. Very hard maths: Mistral 5 Nano 77.54, Muse Glimmer 1.5 74.74, Qwen4 35B-A3B 49.47, Inkling 2 Mini 41.05, Gemma 4 31B 40, Qwen3.6 27B 35.09, Qwen3.6 35B-A3B 20.35. Facts from memory: Mistral 5 Nano 14.7, Qwen4 35B-A3B 12.9, Muse Glimmer 1.5 12.5, Gemma 4 31B 10.9, Qwen3.8 27B 9.7, Inkling 2 Mini 8.6.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-glimmer.svg)

Scores: [Epoch AI](https://epoch.ai/data) (downloaded 26 December 2026) and [LiveBench 2.0](https://livebench.ai) (16 December 2026), both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We drew the chart.

Arena lists a "Muse Glimmer" with no version number, so we don't show its score here for 1.5.

<details>
<summary><h2 id="how-do-i-run-it" style="display:inline">How do I run it?</h2></summary>

Use any app built on llama.cpp that supports Muse Glimmer 1.5. With llama.cpp itself:

    llama-server -m Wicked-Muse-Glimmer-1.5-30B-11.5GB-IQ3_XXS.gguf --jinja -ngl 99 --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0

**To write faster, add the guesser**

This page also has a small second file, [dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf) (1.9 GB). It guesses words ahead, and the model checks each guess. With Lamplight, start it like this:

    llama-server -m Wicked-Muse-Glimmer-1.5-30B-11.5GB-IQ3_XXS.gguf -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-type draft-dflash --jinja -np 1 --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0

Leave out `-ngl`, so Lamplight can fit both files to your card. `-np 1` is for one chat at a time. **On Vulkan, use Lamplight 60 or later:** with 59 the guesser made writing slower. We've only tried it on an NVIDIA card. It's made for this model, so it should work with every size here, but we've only used it with the 11.5 GB file. [Here are the speeds we got](#how-fast-is-it). Meta made the guesser and [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) converted it. This is Unsloth's file, unchanged. WickTrim didn't make it.

**Meta's recommended settings**

Temperature 1.0, top-p 0.95, top-k 64, as in the commands above. Reasoning effort can be low, medium, high or xhigh (the default). Meta suggests high or xhigh for hard problems, coding and agent work.

</details>

<details>
<summary><h2 id="can-it-see-pictures" style="display:inline">Can it see pictures?</h2></summary>

Yes, if you also download one extra file from this page, the vision file (mmproj). Add it to the command:

    llama-server -m Wicked-Muse-Glimmer-1.5-30B-11.5GB-IQ3_XXS.gguf --mmproj mmproj-Wicked-Muse-Glimmer-1.5-30B-BF16.gguf --jinja -ngl 99 --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0

| vision file | download | |
|---|---|---|
| **mmproj-Wicked-Muse-Glimmer-1.5-30B-BF16.gguf** | 3.9 GB | full quality |
| **mmproj-Wicked-Muse-Glimmer-1.5-30B-Q8_0.gguf** | 2.1 GB | smaller, for when room is tight |

You only need one, and it works with every size on this page. Leave room for it on your graphics card, a little more than its own size. It's Meta's own vision part in llama.cpp's ordinary format. WickTrim didn't squeeze it.

<details>
<summary><b>How we checked pictures</b></summary>

We tried our smallest file with five pictures: coloured shapes, a receipt, a bar chart, a newspaper front page and a screenshot of code. It read 5 of 5 correctly in llama.cpp, and 5 of 5 with the smaller vision file. In Lamplight, our own engine, it read 5 of 5. That's a quick check, not a benchmark. The error numbers on this page are for text only.

</details>

</details>

<details>
<summary><h2 id="is-it-as-good-as-other-peoples-files" style="display:inline">Is it as good as other people's files?</h2></summary>

**Our 11.5 GB file has less error on average than four of the five other makers' files from 12.3 to 13.4 GB.** The one ahead of it is Xylolabs' 12.4 GB file. Which is best depends on the size. GSQ-RCO files come from two makers, [Xylolabs](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) and [ISTA DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF). [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) use their own method.

<details>
<summary><b>Which is best at each size</b></summary>

- **10.7 GB download: ours is the closest.** It has 11% less error than Unsloth's UD-IQ2_XXS on Wikipedia text, 22% less on C code and 21% less on other code. Against Xylolabs' IQ2_XXS it has 8%, 28% and 30% less.
- **11.5 GB: ours is the closest, and most of the lead is on code.** It has 19% less error than Unsloth's UD-IQ2_XS on C code and 20% less on other code. On Wikipedia text the two are about level. Against Xylolabs' IQ2_XS it has 7%, 33% and 35% less.
- **12.4 GB: Xylolabs' for plain English.** We have no file here. Their IQ3_XXS has much less error on Wikipedia text than our 11.5 GB file. On code the two are about level, and ours is 0.9 GB smaller.
- **14.1 GB: ours for code, Xylolabs' for plain English.** Ours has 11% more error than their Q3_K_XL on Wikipedia text, 25% less on C code and 17% less on other code. It beats Unsloth's UD-Q3_K_XL on all three, by 6%, 27% and 18%.
- **ISTA DASLab's files:** with about the same graphics memory, our 10.7 and 11.5 GB files have 26% to 52% less error.
- **15.3 GB: no clear win.** Xylolabs' regular IQ4_XS, the same size and not labelled GSQ-RCO, has less error than ours on Wikipedia text, 0.020 against 0.024. Ours has 10% less on C code, and on other code the two are about level. With 0.5 GB more room, Unsloth's UD-IQ4_XS is the better pick: level with ours on Wikipedia text, with much less error on code. For code, our own 14.1 GB file is closer than this one too.
- **16.9 GB: ours is the closest we've scored.** It has 9%, 29% and 21% less error than Xylolabs' regular Q4_K_M, and it fills 0.2 GB more graphics memory. We haven't scored Unsloth's file near this size.
- **19.8 GB: ours is the closest, and also the biggest.** It has 26% to 42% less error than Xylolabs' regular Q5_K_M, and 26% to 35% less than Unsloth's. Both of those are 0.6 GB smaller.

</details>

</details>

<details>
<summary><h2 id="how-does-it-do-on-real-jobs" style="display:inline">How does it do on real jobs?</h2></summary>

We keep 151 jobs of our own that no plan, no rounding and no training of ours ever saw: code, security fixes, Lean proofs, medicine, science, shell, office work and puzzles. A program checks every answer, and code and proofs are run in a locked-down sandbox. 147 of the jobs can be scored for every file. So far our smallest file here has done them, twice, on a rented RTX 4090 with Lamplight 58:

| file | jobs passed, round 1 | round 2 | answers that ran out of words |
|---|---|---|---|
| **10.7GB-IQ2_XXS** | 120 of 147 | 128 of 147 | 0 of 302 |
| the five bigger sizes | not measured yet | | |

**Beside our other models,** against the graphics memory each file needs:

![Jobs passed out of 147 against graphics memory for the file. Dory2 1.5 GB, thinking off: 51.7 jobs, 1.4 GB; Dory2 2.4 GB, thinking off: 62 jobs, 2.2 GB; Dory2 3.0 GB, thinking off: 61.3 jobs, 2.8 GB; Cascade 3 14.3 GB, thinking off: 68 jobs, 13.9 GB, or 2 GB with its experts in ordinary memory; Glimmer 10.7 GB, thinking low: 124 jobs, 10.1 GB; Qwen 4 24.1 GB, thinking off: 105 jobs, 12.3 GB, or 2 GB with its experts in ordinary memory; Mistral 5 Nano 27.3 GB, thinking low: 123 jobs, 27 GB, or 2.7 GB with its experts in ordinary memory; Hy4.1 73.3 GB, thinking off: 108 jobs, 37.5 GB, or 5.1 GB with its experts in ordinary memory.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/jobs-memory.svg)

The more tokens a model writes for a job, the longer you wait for it.

![Tokens written per job, thinking included. Glimmer 10.7 GB 603; Cascade 3 14.3 GB 992; Dory2 3.0 GB 1,097; Dory2 2.4 GB 1,190; Dory2 1.5 GB 1,403; Mistral 5 Nano 27.3 GB 1,418.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/tokens-per-job.svg)

**It ran with thinking on low,** because this model has no way to turn it off.

<details>
<summary><b>Its best and worst kinds of job, and our other models' scores</b></summary>

It passed every C++, Python, JavaScript and Rust job, and every medicine, science and shell one, both times. It was weakest on research math (0 and 1 of 6) and building a small project from a description (0 and 2 of 4). On Lean proofs it passed 7 and 9 of 13. Those are few jobs of each kind, so treat them as hints. We haven't run the full-size original or other makers' files on these jobs, so this doesn't show how much was lost in the squeezing.

**The same jobs on our other models:** with thinking on low, [Mistral 5 Nano](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF#how-does-it-do-on-real-jobs). With thinking off, [Hy4.1](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF#how-does-it-do-on-real-jobs), [Qwen 4](https://huggingface.co/MouseWurX/Wicked-Qwen4-35B-A3B-GGUF#how-does-it-do-on-real-jobs), [Cascade](https://huggingface.co/MouseWurX/Wicked-Cascade3-30B-A3B-GGUF#how-does-it-do-on-real-jobs) and [Dory2](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF#how-does-it-do-on-real-jobs). Thinking can change a score, so compare only models that ran the same way.

</details>

</details>

<details>
<summary><h2 id="does-it-get-stuck-repeating-itself" style="display:inline">Does it get stuck repeating itself?</h2></summary>

We ask each file 10 short questions with one right answer, and have it write 4 long replies. That's a small test: it catches a broken file, not a rare fault.

The three files we've tried got every question right, and none of their long replies got stuck.

On [our real jobs](#how-does-it-do-on-real-jobs), the 10.7 GB file got stuck in none of its 302 answers.

<details>
<summary><b>The results, file by file</b></summary>

| file | short questions right | long replies that got stuck |
|---|---|---|
| **10.7GB-IQ2_XXS** | 10 of 10 | 0 of 4 |
| **11.5GB-IQ3_XXS** | 10 of 10 | 0 of 4 |
| **14.1GB-Q3_K_M** | 10 of 10 | 0 of 4 |
| the three bigger sizes | not measured yet | not measured yet |

</details>

</details>

<details>
<summary><h2 id="how-fast-is-it" style="display:inline">How fast is it?</h2></summary>

**On a home card:** the 11.5 GB file in Lamplight, on a desktop with a 16 GB RTX 5070 Ti, a Ryzen 9800X3D and 32 GB of ordinary memory, on Windows, in tokens a second:

| task | CUDA | Vulkan |
|---|---|---|
| writing code | 113 | 72 to 75 |
| writing an explanation | 124 | 74 to 75 |
| writing a summary | 118 | 79 |
| writing after a 25K prompt | 121 | not measured |
| reading a 4K prompt | 1,888 | 1,696 to 1,808 |
| reading a 25K prompt | 1,808 | not measured |

- **The Vulkan speeds need Lamplight 60 or later.** On 59 the guesser slowed this file down, to between 26 and 41, most likely because Windows had no room left on the card for some of its working memory. Lamplight 60 keeps more room free and gives the chat less, 57K instead of 106K.
- **These speeds need a second file, the dflash guesser**, which guesses words ahead for the model to check. We used Unsloth's Q4_K_M one, which is [on this page too](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf). [Here's how to add it](#how-do-i-run-it). Without a guesser, this file wrote about 59 tokens a second on CUDA, on a build before Lamplight 59. On Vulkan it wrote 52 to 54 without one, with room for a 234K chat.
- **On Vulkan, leave room on the card.** When other programs use so much of it that a 32K chat wouldn't fit beside the guesser, Lamplight 60 leaves the guesser out and says so in its log. With 1.2 or 1.8 GB in use, this file then wrote 51 to 53. One fault is still open: started without the guesser file, with 1.8 GB in use, it fell to about 15 after its first answer. Close other programs that use the card, or start it with the guesser file.
- **How we ran it:** one chat, greedy. [GUPPI](https://github.com/MouseWurX/lamplight#what-is-guppi), Lamplight's automatic setup, chose the settings. CUDA is the average of two runs on December 27, 2026, after a warm-up, with a 99K chat. Vulkan is the lowest and highest of five runs on December 28 and 29, with answers of 512 tokens.
- **Which version:** CUDA ran on a test build close to Lamplight 59, and Vulkan on two test builds from just before 60 with the same fix. We haven't timed the finished releases themselves yet.
- We haven't timed other makers' files, or our four bigger sizes, on that card.

**The 10.7 GB file, with no guessing ahead:** on the same card, with Lamplight 58 on CUDA, it wrote 61 tokens a second with room for a 32K chat, and 60 when Lamplight picked the chat size, 339K. That filled 11.1 and 15.2 GB of graphics memory. It read a prompt of about 2,080 tokens at 2,096 and 2,032 tokens a second. Don't set it beside the table above, which used a guesser.

All our speeds are on [Lamplight](https://github.com/MouseWurX/lamplight), our build of llama.cpp. Other engines will differ. Test the files on yours if you like, and [share your numbers](#can-you-tell-us-how-it-went).

<details>
<summary><b>Every size, on a rented A100</b></summary>

Writing speed in tokens a second, on a rented NVIDIA A100. It moves by up to 5% from run to run.

| file | ours | llama.cpp's file of the same type |
|---|---|---|
| **10.7GB-IQ2_XXS** | not measured | not measured |
| **11.5GB-IQ3_XXS** | not measured | not measured |
| **14.1GB-Q3_K_M** | 53 | not measured |
| **15.3GB-IQ4_XS** | 67 | 68 |
| **16.9GB-Q4_K_M** | 54 | 52 |
| **19.8GB-Q5_K_M** | 48 | 46 |

</details>

</details>

<details>
<summary><h2 id="what-is-not-checked-yet" style="display:inline">What is not checked yet?</h2></summary>

- Real jobs, on the five bigger sizes, the full-size original and other makers' files.
- Questions and long replies, for the three biggest files.
- Speed on home cards, for every size but 10.7 and 11.5 GB, and memory used there, for every size but 10.7 GB.
- Error on anything but Wikipedia text and code.
- Long chats and long agent work with tools.
- Picture quality beyond a five-picture check.
- Error and speed in engines other than Lamplight, our build of llama.cpp.

</details>

<details>
<summary><h2 id="can-i-check-this-or-make-my-own" style="display:inline">Can I check this, or make my own?</h2></summary>

Yes. The [WickTrim repo](https://github.com/MouseWurX/WickTrim) has [the code](https://github.com/MouseWurX/WickTrim/tree/main/src/wicktrim/scripts), [a guide to checking our work](https://github.com/MouseWurX/WickTrim/blob/main/docs/reproduce.md), and [our raw test scores](https://github.com/MouseWurX/WickTrim/tree/main/runs). We've used it on four large models so far. A new kind of model may need extra work.

**Our measurements of this model are a dataset of their own:** [Muse-Glimmer-1.5-30B-Quantization-Statistics](https://huggingface.co/datasets/MouseWurX/Muse-Glimmer-1.5-30B-Quantization-Statistics). It has estimates of what each part costs to shrink, real tests of single layers and groups of parts, and the importance matrix. Use it to plan your own files.

</details>

<details>
<summary><h2 id="how-does-it-work" style="display:inline">How does it work?</h2></summary>

Some parts of a model matter more than others. WickTrim estimates which ones, gives them more space, and takes it from the parts that matter less. Then it corrects the estimate by really squeezing a few: 6 of the 52 layers for the three biggest files, and 12 groups of parts as well for the three smallest. Then it searches for a better way to round the numbers. Nothing is cut out and nothing is retrained.

</details>

<details>
<summary><h2 id="which-papers-is-this-built-on" style="display:inline">Which papers is this built on?</h2></summary>

**The original model**

- We found no paper on Muse Glimmer 1.5. Meta describe it in [their announcement](https://research.meta.ai/blog/muse-glimmer-1-5).

**How we make the files**

- **NariQ: Sub-3-Bit Quantization for Long-Horizon Agentic Tasks** (Doyeob Kim, Nari Labs, 2026; [arXiv 2611.26157](https://arxiv.org/abs/2611.26157)). Our planner grew from its idea of choosing a size for each part under a fixed total.
- **Model Compression with Exact Budget Constraints via Riemannian Manifolds**, known as RCO (Michael Helcig and Dan Alistarh, 2026; [arXiv 2605.00649](https://arxiv.org/abs/2605.00649), [code](https://github.com/IST-DASLab/RCO)). It chooses types under an exact file size, as our planner does.
- **Model-Preserving Adaptive Rounding**, known as YAQA (Albert Tseng, Zhaofeng Sun and Christopher De Sa, 2025; [arXiv 2505.22988](https://arxiv.org/abs/2505.22988)). Our estimate of what each part costs to shrink follows it, by looking at both what goes into a part and what comes out.
- **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers** (Elias Frantar, Saleh Ashkboos, Torsten Hoefler and Dan Alistarh, 2022; [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)). Our rounding measures a part's error as it does, on the inputs that part really gets.
- **GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling** (Alireza Dadgarnia and others, 2026; [arXiv 2604.18556](https://arxiv.org/abs/2604.18556), [code](https://github.com/IST-DASLab/GSQ)). Our rounding has the same goal. The way we search for it is our own, and we don't use their code.

**How we measure them**

- **On Information and Sufficiency** (Solomon Kullback and Richard Leibler, 1951; [Annals of Mathematical Statistics 22(1), 79 to 86](https://doi.org/10.1214/aoms/1177729694)). It's where KL divergence, the error on this page, comes from.
- **Pointer Sentinel Mixture Models** (Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, 2016; [arXiv 1609.07843](https://arxiv.org/abs/1609.07843)). It introduced WikiText-2. The Wikipedia text in our first test comes from it. The charts use newer pages.

**How to tell whether answers got better or worse**

These are the tests we use. We don't have a fair before-and-after pair for this model's files yet, so this says nothing about how well they answer.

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

- **Comment here:** [start a discussion on this page](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF/discussions/new), or [read what others said](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF/discussions). You need a free Hugging Face account.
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

Error here is the mean KL divergence from the full BF16 model, over 32 pieces of 2,048 tokens. The Wikipedia pieces are from April 2026, the C code is from zstd, libuv and LevelDB, and the other code is Python, Rust and TypeScript from Flask, ripgrep and Vue. This is every public file we've scored on them, by the graphics memory it fills. That is the download without the word embeddings, which can stay in ordinary memory. ISTA DASLab keep theirs at full precision, so their downloads are bigger. The Xylolabs rows not marked GSQ-RCO are [their regular files](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-GGUF), which use their own mix of llama.cpp's types. They don't say how those are rounded. We haven't scored llama.cpp's own recipe on this text yet. The table after this one has it on our first test.

| file | download | graphics memory | Wikipedia | C code | other code |
|---|---|---|---|---|---|
| ISTA DASLab IQ2_XS | 11.0 GB | 8.3 GB | 0.301 | 0.246 | 0.280 |
| ISTA DASLab IQ2_S | 11.8 GB | 9.1 GB | 0.234 | 0.212 | 0.228 |
| Xylolabs GSQ-RCO IQ2_XXS | 10.7 GB | 9.9 GB | 0.118 | 0.117 | 0.130 |
| ISTA DASLab IQ3_XXS | 12.6 GB | 9.9 GB | 0.169 | 0.163 | 0.189 |
| **ours, 10.7GB-IQ2_XXS** | 10.7 GB | 10.1 GB | **0.108** | **0.084** | **0.091** |
| Unsloth UD-IQ2_XXS | 10.7 GB | 10.2 GB | 0.121 | 0.109 | 0.115 |
| Xylolabs IQ3_XXS | 11.1 GB | 10.4 GB | 0.105 | 0.158 | 0.164 |
| Xylolabs GSQ-RCO IQ2_XS | 11.5 GB | 10.7 GB | 0.085 | 0.093 | 0.101 |
| ISTA DASLab IQ3_S | 13.4 GB | 10.8 GB | 0.107 | 0.111 | 0.128 |
| **ours, 11.5GB-IQ3_XXS** | 11.5 GB | 10.9 GB | **0.079** | **0.062** | **0.066** |
| Unsloth UD-IQ2_XS | 11.5 GB | 10.9 GB | 0.085 | 0.077 | 0.082 |
| Unsloth UD-IQ2_M | 12.3 GB | 11.5 GB | 0.078 | 0.075 | 0.081 |
| Xylolabs GSQ-RCO IQ3_XXS | 12.4 GB | 11.7 GB | 0.056 | 0.066 | 0.067 |
| Xylolabs IQ3_S | 12.5 GB | 11.8 GB | 0.060 | 0.090 | 0.098 |
| Xylolabs Q3_K_M | 13.7 GB | 13.0 GB | 0.038 | 0.060 | 0.065 |
| **ours, 14.1GB-Q3_K_M** | 14.1 GB | 13.3 GB | **0.034** | **0.026** | **0.032** |
| Xylolabs GSQ-RCO Q3_K_XL | 14.1 GB | 13.3 GB | 0.031 | 0.035 | 0.038 |
| Unsloth UD-Q3_K_XL | 14.1 GB | 13.4 GB | 0.036 | 0.036 | 0.039 |
| Xylolabs IQ4_XS | 15.2 GB | 14.5 GB | 0.020 | 0.034 | 0.035 |
| **ours, 15.3GB-IQ4_XS** | 15.3 GB | 14.5 GB | **0.024** | **0.031** | **0.034** |
| Unsloth UD-IQ4_XS | 15.7 GB | 15.0 GB | 0.024 | 0.024 | 0.025 |
| Xylolabs Q4_K_M | 16.9 GB | 16.0 GB | 0.013 | 0.021 | 0.021 |
| **ours, 16.9GB-Q4_K_M** | 16.9 GB | 16.2 GB | **0.011** | **0.015** | **0.017** |
| Unsloth UD-Q5_K_M | 19.2 GB | 18.1 GB | 0.007 | 0.008 | 0.008 |
| Xylolabs Q5_K_M | 19.2 GB | 18.3 GB | 0.006 | 0.010 | 0.010 |
| **ours, 19.8GB-Q5_K_M** | 19.8 GB | 18.9 GB | **0.005** | **0.006** | **0.006** |

</details>

<details>
<summary><b>Unsloth's own error numbers</b></summary>

Unsloth also publish [their own error numbers](https://unsloth.ai/docs/models/muse-glimmer). They average 10 kinds of text, so don't compare them with ours:

![Glimmer 1.5 30B: Unsloth's own error numbers, on their test. UD-IQ2_XXS, 10.74 GB: 0.1085; UD-IQ2_XS, 11.51 GB: 0.0835; UD-IQ2_M, 12.25 GB: 0.0749; UD-Q2_K_XL, 12.44 GB: 0.0711; UD-IQ3_XXS, 13.12 GB: 0.0566; UD-IQ3_M, 13.35 GB: 0.0545; UD-Q3_K_XL, 14.12 GB: 0.0454; UD-IQ4_XS, 15.68 GB: 0.0312; UD-Q5_K_M, 19.19 GB: 0.0142; UD-Q5_K_L, 19.77 GB: 0.0129; UD-Q5_K_XL, 21.78 GB: 0.0105; UD-Q6_K_XL, 26.25 GB: 0.0066; Q8_0, 29.61 GB: 0.0054.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/glimmer-unsloth.svg)

</details>

<details>
<summary><b>Our first test, and speed</b></summary>

**Our first test, and speed.** This table uses other text: WikiText-2's test part, and llama.cpp's own C and C++. We measured six layers on that same Wikipedia text while planning, so it flatters our files, and the fresh scores above are the fair ones. The llama.cpp files here are ones we made at our exact sizes. Speeds are from one rented A100 and move by up to 5%.

| size | | file | error, Wikipedia | error, code | write speed |
|---|---|---|---|---|---|
| IQ4_XS | **WickTrim** | 15.26 GB | **0.015** | **0.016** | 67 t/s |
| | llama.cpp | 15.26 GB | 0.022 | 0.019 | 68 t/s |
| Q4_K_M | **WickTrim** | 16.94 GB | **0.008** | **0.008** | 54 t/s |
| | llama.cpp | 16.94 GB | 0.017 | 0.014 | 52 t/s |
| Q5_K_M | **WickTrim** | 19.81 GB | **0.003** | **0.003** | 48 t/s |
| | llama.cpp | 19.81 GB | 0.005 | 0.004 | 46 t/s |

</details>

<details>
<summary><b>How we made and measured them</b></summary>

- **How the 10.7 and 11.5 GB files were made.** They have a new plan, which keeps the word embeddings and the output layer small, as Unsloth's files do. They use an importance matrix made from three times as much text as before, then our learned rounding. That rounding leaves the 2-bit and 3-bit numbers a little too small overall, so as a last step we scaled them half-way back up. There is no R in these names because we kept the names the page already had.
- **How the 14.1 GB file was made.** It has an older plan and our learned rounding, with no scaling. Scaling it made no clear difference.
- **Choosing between versions.** We made each new file more than once and picked by its scores on the fresh text, so small leads may be partly luck. We also picked how far to scale the 10.7 and 11.5 GB files that way, from three choices. The prices behind the plans were calculated, then corrected with real tests: 6 of the 52 layers, then 12 groups of parts. Those tests were scored on our first test's texts, so we don't quote those scores for these three.
- **Do they work?** Each one got 10 of 10 short questions right, and none of their 4 long replies got stuck repeating. The 14.1 GB file writes 53 tokens a second. We haven't timed the new 10.7 and 11.5 GB files on that card. The ones they replaced have the same sizes and types, and wrote 53 and 54 tokens a second, against 52 for llama.cpp's IQ3_XXS.
- **The 10.7 and 11.5 GB files were replaced on 24 December, under the same names.** The new ones have 11% to 19% less error on code than the first ones and are about level on Wikipedia text. If your copy's checksum isn't the one below, you have an older file. The older ones are in this page's history, and the paper has their scores.
- All the Glimmer files we scored, theirs and ours, are in [the paper](https://huggingface.co/spaces/MouseWurX/WickTrim-paper).
- We measured on [Lamplight](https://github.com/MouseWurX/lamplight), our build of llama.cpp. Other engines, other home graphics cards and real tasks are unproven in our lab, as we have yet to test.
- Part of the text we used to decide which parts matter is private. You can rebuild the plan behind each file exactly from the numbers we publish, but not repeat the calculation behind them.

</details>

</details>

<details>
<summary><h2 id="checksums" style="display:inline">Checksums</h2></summary>

We renamed these files on 26 December 2026. Only the names changed, so a copy you already have is the same file. For a short time that day they had other names, starting with `Wicked-Glimmer1.5-30B-Muse-`.

| file | sha256 starts | name before |
|---|---|---|
| 10.7GB-IQ2_XXS | `6cbd7bf4dc9a4c03` | WICK-10.7GB-IQ2_XXS |
| 11.5GB-IQ3_XXS | `c972ee6ef1862b10` | WICK-11.5GB-IQ3_XXS |
| 14.1GB-Q3_K_M | `68590f136cb9a42e` | WICK-14.1GB-R-Q3_K_M |
| 15.3GB-IQ4_XS | `6aa29e3f613b67c4` | WICK-4-R-IQ4_XS |
| 16.9GB-Q4_K_M | `8ca61571b86797e1` | WICK-4-R-Q4_K_M |
| 19.8GB-Q5_K_M | `8cd91ce99a764426` | WICK-5-R-Q5_K_M |
| mmproj BF16 | `efd95b3b544c5c31` | new |
| mmproj Q8_0 | `d8a19d91ba81b9c5` | new |
| dflash Q4_K_M | `06617fd223cfaaa9` | Unsloth's file, same name |

</details>

## Licence and credit

Built on [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp). The papers behind these files have [a section of their own](#which-papers-is-this-built-on), and our report credits everyone.

The model is Meta's, and all credit for what it knows and does is theirs. The dflash guesser is Meta's too, converted by [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) and shared under the same licence. Licence: [Apache-2.0](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF/blob/main/LICENSE), as Meta's model. What we changed is in [NOTICE](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF/blob/main/NOTICE).

