---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
tags: [nemochonk, moe, gguf, wicktrim, imatrix, mixed-precision, llama.cpp]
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
<a href="https://sentinelaipartners.com/model-testing/wickednanoiq3"><img src="https://img.shields.io/badge/Outside_test-Sentinel_AI_Partners-c2700c" alt="Outside test by Sentinel AI Partners"></a>
<a href="#can-it-see-pictures" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-vision.svg" alt="Capable of Vision"></a>
<a href="https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-moe.svg" alt="Mixture of Experts"></a>
<a href="https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md"><img src="https://img.shields.io/badge/License-Mistral_5_Ecosystem-666666" alt="License"></a>
</p>

# Wicked NemoChonk 95B-A7B Mistral 5 Nano GGUF

### Trimming the wick lets it burn brighter with less

This is [Mistral's 95B model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), made small enough to run at home. Shrinking a model always makes its answers a little different from the original's. WickTrim works to keep that difference small. It handles text, and [pictures too](#can-it-see-pictures) with one extra file. We stop at 46 GB. If you have room for 50 GB, [other makers' files are closer](#is-it-as-good-as-other-peoples-files).

Mistral made the original model. This is our own version, not an official Mistral release, and Mistral doesn't endorse it.

**Release times**

| what | date and time (UTC) |
|---|---|
| Mistral announced the original | December 17, 2026, 15:23 ([Mistral's first post](https://x.com/MistralAI/status/2133583970558263676)) |
| Original's files on Hugging Face | December 17, 2026, 16:29 ([upload history](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/commits/main)) |
| Our first WickTrim file | December 23, 2026, 09:56 ([upload history](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF/commits/main)) |
| All our sizes up | December 23, 2026, 15:19 |

Files can be uploaded before a page opens to everyone.

<!-- feedback-top -->
> **Tried it? Please tell us how it went.** Good or bad, your report helps make the next files better. [Here's how to reach us and how to help](#can-you-tell-us-how-it-went).
<!-- /feedback-top -->

<details>
<summary><h2 id="which-file-should-i-download" style="display:inline">Which file should I download?</h2></summary>

Pick the biggest one that fits your graphics card and ordinary memory together, with some room to spare.

How often each file picks the same next word as the full-size model:

| file | download | graphics memory it fills | Wikipedia | C code | other code |
|---|---|---|---|---|---|
| **27.3GB-IQ2_XXS** | 27.3 GB | 27.0 GB | 84.7% | 89.2% | 89.6% |
| **29.8GB-IQ2_XXS** | 29.8 GB | 29.0 GB | 85.9% | 89.8% | 90.3% |
| **34.0GB-IQ2_M** | 34.0 GB | 33.1 GB | 88.7% | 91.6% | 92.1% |
| **40.0GB-IQ3_XXS** | 40.0 GB | 39.1 GB | 92.4% | 94.1% | 94.3% |
| **45.9GB-IQ3_M** | 45.9 GB | 45.1 GB | 94.1% | 95.2% | 95.7% |

![Where each file of Wicked Mistral 5 Nano can sit. Graphics memory for the file alone: 27.3GB-IQ2_XXS 27.0 GB with the experts on the card, 2.7 GB with them off it; 29.8GB-IQ2_XXS 29.0 GB with the experts on the card, 4.6 GB with them off it; 34.0GB-IQ2_M 33.1 GB with the experts on the card, 4.6 GB with them off it; 40.0GB-IQ3_XXS 39.1 GB with the experts on the card, 4.6 GB with them off it; 45.9GB-IQ3_M 45.1 GB with the experts on the card, 4.6 GB with them off it.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/memory-nemochonk.svg)

**If your card is too small, the experts can move.** Add `--cpu-moe` in llama.cpp and they stay in ordinary memory, so only the teal part has to fit on the card, plus the chat. We worked this out from the files, and we haven't timed them with every expert there.

- **If you have the room, go to 40 GB or more.** The 40 GB file has about half the error of the 34 GB one. For comparison, Mistral's own release is 53 GB.
- **The 27 and 34 GB files can get stuck** repeating themselves. [Here's how often](#does-it-get-stuck-repeating-itself).

<details>
<summary><b>Details</b></summary>

**Same next word** is how often our file's first choice for the next word is the same as the full-size model's. 100% would be a perfect copy. A different word isn't always a wrong one. The text is fresh: Wikipedia pages from April 2026, C code from three projects, and Python, Rust and TypeScript from three more.

**Graphics memory** is for the model alone. We worked it out from the file: the download without its word embeddings, which can stay in ordinary memory. The chat needs some room on top. If your card is smaller than this, the experts can stay in ordinary memory too.

</details>

</details>

## How much error, and on what?

**Error**, in the charts below, is how far the small model strays from the full one when it picks its next word. Lower is better, and 0 would be a perfect copy.

![NemoChonk 95B: error on Wikipedia text, lower is better. WickTrim: 27 GB 0.128, 30 GB 0.114, 34 GB 0.071, 40 GB 0.032, 46 GB 0.019; Xylolabs GSQ-RCO: 28 GB 0.133, 32 GB 0.087, 38 GB 0.056, 41 GB 0.037, 44 GB 0.023, 50 GB 0.008; Unsloth: 27 GB 0.263, 38 GB 0.059, 41 GB 0.051, 50 GB 0.009; Xylolabs regular files: 28 GB 0.615, 40 GB 0.096; llama.cpp recipe: not scored on this text yet; ISTA DASLab: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/nemochonk-fresh-wiki.svg)

More error means different answers, not always worse ones. [Here's our paper on why.](https://huggingface.co/spaces/MouseWurX/Different-is-not-worse)

<details>
<summary><b>More (at 50 GB, other makers' files are closer)</b></summary>

![NemoChonk 95B: error on C code, lower is better. WickTrim: 27 GB 0.215, 30 GB 0.200, 34 GB 0.144, 40 GB 0.076, 46 GB 0.048; Xylolabs GSQ-RCO: 28 GB 0.838, 32 GB 0.725, 38 GB 0.517, 41 GB 0.079, 44 GB 0.054, 50 GB 0.015; Unsloth: 27 GB 0.336, 38 GB 0.104, 41 GB 0.089, 50 GB 0.015; Xylolabs regular files: 28 GB 0.711, 40 GB 0.196; llama.cpp recipe: not scored on this text yet; ISTA DASLab: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/nemochonk-fresh-c.svg)

![NemoChonk 95B: error on other code, lower is better. WickTrim: 27 GB 0.171, 30 GB 0.160, 34 GB 0.108, 40 GB 0.057, 46 GB 0.035; Xylolabs GSQ-RCO: 28 GB 0.526, 32 GB 0.406, 38 GB 0.294, 41 GB 0.060, 44 GB 0.042, 50 GB 0.012; Unsloth: 27 GB 0.246, 38 GB 0.073, 41 GB 0.061, 50 GB 0.010; Xylolabs regular files: 28 GB 0.604, 40 GB 0.145; llama.cpp recipe: not scored on this text yet; ISTA DASLab: no files for this model.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/nemochonk-fresh-other.svg)

These charts show every maker whose files we've scored, including the sizes where theirs beat ours. ISTA DASLab have no file of this model that we could find. "Xylolabs other" is their regular files, not labelled GSQ-RCO. We called those llama.cpp's own files here until 24 December, and that was wrong.

</details>

## How good is the original model?

**These are Mistral's original, full-size model's scores, from the benchmark makers. They are not our files' scores.** We haven't run these tests on our files. The error numbers above show how far each of ours strays from the original.

![Scores of the original models, not our files. Mistral 5 Nano "NemoChonk" 95B-A7B: first or level here on 7 of 8 tests. General ability: Mistral 5 Nano 157.43, Muse Glimmer 1.5 156.81, Qwen4 35B-A3B 150.88, Mistral Medium 3.5 139.62. Real work, overall: Mistral 5 Nano 64.55, Muse Glimmer 1.5 61.18, Qwen4 35B-A3B 57.36, Nemotron 3.5 Super VL 43.67. Coding: Mistral 5 Nano 61.5, Muse Glimmer 1.5 55.6, Qwen4 35B-A3B 53.1, Nemotron 3.5 Super VL 33.7. Long jobs on its own: Mistral 5 Nano 39.5, Muse Glimmer 1.5 37, Qwen4 35B-A3B 24.7, Nemotron 3.5 Super VL 12. Research: Muse Glimmer 1.5 81.3, Qwen4 35B-A3B 77.5, Mistral 5 Nano 68.4, Nemotron 3.5 Super VL 67.1. Using a web browser: Mistral 5 Nano 58, Qwen4 35B-A3B 49.9, Muse Glimmer 1.5 48.4, Nemotron 3.5 Super VL 21.6. Very hard maths: Mistral 5 Nano 77.54, Muse Glimmer 1.5 74.74, Qwen4 35B-A3B 49.47. Facts from memory: Mistral 5 Nano 14.7, Qwen4 35B-A3B 12.9, Muse Glimmer 1.5 12.5.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-nemochonk.svg)

Scores: [Epoch AI](https://epoch.ai/data) (downloaded 26 December 2026) and [LiveBench 2.0](https://livebench.ai) (16 December 2026), both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We drew the chart.

**Arena's agent score.** This one comes from people's real tasks, not a fixed test.

![Scores of the original models, not our files. Mistral 5 Nano "NemoChonk" 95B-A7B: Arena's top agent score near its size. Agent work, overall: Hy4.1 Flash 1106, Qwen4 35B-A3B 1090.17, Mistral 5 Nano 1084.8, Mistral Medium 3.5 919.44, Nemotron 3.5 Super VL 880.81. Agent coding: Hy4.1 Flash 1147, Mistral 5 Nano 1113.69, Qwen4 35B-A3B 1100.07, Mistral Medium 3.5 897.13, Nemotron 3.5 Super VL 878.94. Agent office work: Hy4.1 Flash 1124, Qwen4 35B-A3B 1104.16, Mistral 5 Nano 1091.28, Mistral Medium 3.5 880.68, Nemotron 3.5 Super VL 872.24.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-arena-nemochonk.svg)

Scores: [Arena](https://arena.ai), Agent Arena board of 23 December 2026. They come from its data file ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), except Hy4.1 Flash, read from its page on arena.ai. We drew this chart too.

<details>
<summary><h2 id="how-do-i-run-it" style="display:inline">How do I run it?</h2></summary>

Use any app built on llama.cpp that supports NemoChonk. With llama.cpp itself:

    llama-server -m Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-40.0GB-IQ3_XXS.gguf --jinja -ngl 99 -c 32768 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005

If your graphics card is too small for the whole file, add `--cpu-moe`. That keeps the experts, which are most of the file, in your computer's ordinary memory. We haven't timed these files that way yet.

**Mistral's recommended settings**

Temperature 1.0, top-p 1.0, min-p 0.005, as in the command above. Reasoning effort can be low, high (the default) or max.

</details>

<details>
<summary><h2 id="can-it-see-pictures" style="display:inline">Can it see pictures?</h2></summary>

Yes, if you also download one extra file from this page, the vision file (mmproj). Add it to the command:

    llama-server -m Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-40.0GB-IQ3_XXS.gguf --mmproj mmproj-Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-BF16.gguf --jinja -ngl 99 -c 32768 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005

| vision file | download | |
|---|---|---|
| **mmproj-Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-BF16.gguf** | 3.4 GB | full quality |
| **mmproj-Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-Q8_0.gguf** | 1.8 GB | smaller, for when room is tight |

You only need one, and it works with every size on this page. Leave room for it on your graphics card, a little more than its own size. It's Mistral's own vision part in llama.cpp's ordinary format. WickTrim didn't squeeze it.

<details>
<summary><b>How we checked pictures</b></summary>

We tried our smallest file with five pictures: coloured shapes, a receipt, a bar chart, a newspaper front page and a screenshot of code. It read 5 of 5 correctly in llama.cpp, and 5 of 5 with the smaller vision file. In Lamplight, our own engine, it read 5 of 5. That's a quick check, not a benchmark. The error numbers on this page are for text only.

</details>

</details>

<details>
<summary><h2 id="is-it-as-good-as-other-peoples-files" style="display:inline">Is it as good as other people's files?</h2></summary>

**Our 40.0 GB file has less error on all three texts than all three other makers' files from 40.6 to 41.4 GB.** Up to 46 GB ours do well on these tests. At 50 GB theirs are much closer. [Xylolabs](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) make GSQ-RCO files of this model, and [Unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) use their own method.

<details>
<summary><b>Against each maker, size by size</b></summary>

- **27 to 30 GB:** our 27.3 GB file is 0.9 GB smaller than Xylolabs' IQ2_XXS. It has 4% less error on Wikipedia text, 74% less on C code and 67% less on other code. It also has 30% to 51% less than Unsloth's, which is 0.6 GB smaller.
- **32 to 38 GB:** Xylolabs' two files do well on Wikipedia text and badly on code, with 3 to 5 times the error of our 34 GB file. Unsloth's 38.3 GB file is a good one. Our 40 GB file has 21% to 46% less error than it, and is 1.7 GB bigger.
- **40 GB:** ours is 1.4 GB smaller than Xylolabs' IQ3_XXS. It has 13% less error on Wikipedia text. On code it's only slightly ahead, by 4% and 5%. It has 7% to 37% less than Unsloth's file, also 1.4 GB bigger.
- **44 to 46 GB: close to a tie.** Our 46 GB file has 12% to 20% less error than Xylolabs' IQ3_S, but it's 1.7 GB bigger. Going by the line between our own sizes, we'd be about level at theirs. That's an estimate, not a test.
- **50 GB: take theirs.** We have no file that big. Unsloth's UD-Q3_K_XL and Xylolabs' Q3_K_XL have about half the error of our biggest file on Wikipedia text, and about a third on code.

All these scores are on fresh text that we never used to plan or round a file. We did use them to choose the 27.3 GB file from three we made, so its small lead on Wikipedia text could be partly luck.

</details>

</details>

<details>
<summary><h2 id="how-does-it-do-on-real-jobs" style="display:inline">How does it do on real jobs?</h2></summary>

We keep 151 jobs of our own that no plan, no rounding and no training of ours ever saw: code, security fixes, Lean proofs, medicine, science, shell, office work and puzzles. A program checks every answer, and code and proofs are run in a locked-down sandbox. 147 of the jobs can be scored for every file. So far our smallest file here has done them, twice, on a rented RTX 6000 Ada with Lamplight 58:

| file | jobs passed, round 1 | round 2 | answers that ran out of words |
|---|---|---|---|
| **27.3GB-IQ2_XXS** | 128 of 147 | 118 of 147 | 7 of 302 |
| the four bigger sizes | not measured yet | | |

**Beside our other models,** against the graphics memory each file needs:

![Jobs passed out of 147 against graphics memory for the file. Dory2 1.5 GB, thinking off: 51.7 jobs, 1.4 GB; Dory2 2.4 GB, thinking off: 62 jobs, 2.2 GB; Dory2 3.0 GB, thinking off: 61.3 jobs, 2.8 GB; Cascade 3 14.3 GB, thinking off: 68 jobs, 13.9 GB, or 2 GB with its experts in ordinary memory; Glimmer 10.7 GB, thinking low: 124 jobs, 10.1 GB; Qwen 4 24.1 GB, thinking off: 105 jobs, 12.3 GB, or 2 GB with its experts in ordinary memory; Mistral 5 Nano 27.3 GB, thinking low: 123 jobs, 27 GB, or 2.7 GB with its experts in ordinary memory; Hy4.1 73.3 GB, thinking off: 108 jobs, 37.5 GB, or 5.1 GB with its experts in ordinary memory.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/jobs-memory.svg)

The more tokens a model writes for a job, the longer you wait for it.

![Tokens written per job, thinking included. Glimmer 10.7 GB 603; Cascade 3 14.3 GB 992; Dory2 3.0 GB 1,097; Dory2 2.4 GB 1,190; Dory2 1.5 GB 1,403; Mistral 5 Nano 27.3 GB 1,418.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/tokens-per-job.svg)

**It ran with thinking on low,** because this model has no way to turn it off.

<details>
<summary><b>Its best and worst kinds of job, and our other models' scores</b></summary>

It passed every Python, Java, JavaScript and Rust job, and every medicine, science and shell one, both times. It was weakest on writing attack-detection rules (0 and 1 of 4) and research math (1 and 3 of 6). Lean proofs swung a lot: 11 of 13 in the first round, 5 of 13 in the second. Those are few jobs of each kind, so treat them as hints. We haven't run the full-size original or other makers' files on these jobs, so this doesn't show how much was lost in the squeezing.

**The same jobs on our other models:** with thinking on low, [Glimmer](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF#how-does-it-do-on-real-jobs). With thinking off, [Hy4.1](https://huggingface.co/MouseWurX/Wicked-Hy4.1-Flash-220B-A12B-GGUF#how-does-it-do-on-real-jobs), [Qwen 4](https://huggingface.co/MouseWurX/Wicked-Qwen4-35B-A3B-GGUF#how-does-it-do-on-real-jobs), [Cascade](https://huggingface.co/MouseWurX/Wicked-Cascade3-30B-A3B-GGUF#how-does-it-do-on-real-jobs) and [Dory2](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF#how-does-it-do-on-real-jobs). Thinking can change a score, so compare only models that ran the same way.

</details>

</details>

<details open>
<summary><h2 id="what-did-an-outside-tester-find" style="display:inline">What did an outside tester find?</h2></summary>

[Sentinel AI Partners](https://sentinelaipartners.com/model-testing/wickednanoiq3) tested our IQ3_XXS file (the 40.0 GB one) on December 27, 2026. It was unsolicited: they did it on their own initiative, and we didn't run or grade it. Tests like this are welcome. Our own tests make up the rest of this page, apart from [the original model's scores](#how-good-is-the-original-model).

| what they scored | out of 100 |
|---|---|
| code review | 85.8 |
| speed (their own formula, mostly quality) | 72.6 |
| visual quality | 72.0 |
| knowledge (GPQA, 30 of 50 right) | 60.0 |
| answer discipline | 60.0 |
| game logic | 56.7 |
| **overall** | **62.3** |

That placed it 33rd of the 53 models on their board when we looked on December 29. They used an RTX 5090 with 128 GB of ordinary memory and a different engine, from the Strata family, where it averaged 11.7 tokens a second. The visual and game logic scores are from after they fixed faults in some of the programs it wrote. [Their page](https://sentinelaipartners.com/model-testing/wickednanoiq3) shows the programs, the first tries and how each score was worked out.

</details>

<details>
<summary><h2 id="does-it-get-stuck-repeating-itself" style="display:inline">Does it get stuck repeating itself?</h2></summary>

We ask each file 10 short questions with one right answer, and have it write 4 long replies. That's a small test: it catches a broken file, not a rare fault.

| file | short questions right | long replies that got stuck |
|---|---|---|
| **27.3GB-IQ2_XXS** | 10 of 10 | 1 of 4 |
| **29.8GB-IQ2_XXS** | 10 of 10 | 0 of 4 |
| **34.0GB-IQ2_M** | 10 of 10 | 1 of 4 |
| **40.0GB-IQ3_XXS** | 10 of 10 | 0 of 4 |
| **45.9GB-IQ3_M** | 10 of 10 | 0 of 4 |

Mistral's own full-size model gets stuck sometimes too: in 16 of 255 long replies it wrote for us. On [our real jobs](#how-does-it-do-on-real-jobs), the 27.3 GB file got stuck in none of its 302 answers.

</details>

<details>
<summary><h2 id="how-fast-is-it" style="display:inline">How fast is it?</h2></summary>

**On a home card:** the 29.8 GB file in Lamplight, on a desktop with a 16 GB RTX 5070 Ti, a Ryzen 9800X3D and 32 GB of ordinary memory, on Windows, in tokens a second:

| task | CUDA | Vulkan |
|---|---|---|
| writing code | 71 | 44 |
| writing an explanation | 68 | 44 |
| writing a summary | 71 | 45 |
| writing after a 28K prompt | 62 | 40 |
| reading a 4.5K prompt | 1,085 | 710 |
| reading a 28K prompt | 1,250 | 670 |

- **How we ran it:** one chat, greedy, with no guessing ahead. [GUPPI](https://github.com/MouseWurX/lamplight#what-is-guppi), Lamplight's automatic setup, chose the settings. Most of the experts sat in ordinary memory.
- **Which version:** the writing speeds are from December 30, 2026, on a test build made between Lamplight 60 and 61. The reading speeds are from Lamplight 59, on December 29. We haven't timed the finished 61 release yet.
- **Expect some spread:** our earlier tests of this file, on older builds and with other prompts and answer lengths, wrote 58 to 75 on CUDA and 36 to 44 on Vulkan. In the December 30 test, a build from December 24 wrote 60 to 68 and 35 to 40.
- We haven't timed other makers' files, or our three bigger sizes, on that card.

**The 27.3 GB file, with no guessing ahead:** on the same card, with Lamplight 58 on CUDA:

| setting | chat length | writing, tokens a second | reading, tokens a second | graphics memory filled |
|---|---|---|---|---|
| as it comes | 66K | 84 | 1,260 | 15.0 GB |
| chat set by hand, Lamplight's own fitting off | 32K | 59 | 745 | 14.9 GB |

Each row is the middle of six runs on December 29, with a prompt of about 2,080 tokens and answers of 512. As it comes, writing ranged from 82 to 85. The file is bigger than the card, so most experts sit in ordinary memory. In the second row only about 0.3 GB of that was free at the lowest point, so it also shows a nearly full computer, and its writing ranged from 49 to 61. Don't set this table beside the one above: the two tests were not the same.

All our speeds are on [Lamplight](https://github.com/MouseWurX/lamplight), our build of llama.cpp. Other engines will differ. Test the files on yours if you like, and [share your numbers](#can-you-tell-us-how-it-went).

<details>
<summary><b>Every size, on a rented A100</b></summary>

Writing speed in tokens a second, on a rented NVIDIA A100, timed in turns.

| file | ours |
|---|---|
| **27.3GB-IQ2_XXS** | 105 |
| **29.8GB-IQ2_XXS** | 89 |
| **34.0GB-IQ2_M** | 86 |
| **40.0GB-IQ3_XXS** | 84 |
| **45.9GB-IQ3_M** | 90 |

</details>

</details>

<details>
<summary><h2 id="what-is-not-checked-yet" style="display:inline">What is not checked yet?</h2></summary>

- Real jobs, on the four bigger sizes, the full-size original and other makers' files.
- Speed on home cards, for every size but 27.3 and 29.8 GB, and with plain llama.cpp's `--cpu-moe`.
- Error on anything but Wikipedia text and code.
- Long chats and long agent work with tools.
- Picture quality beyond a five-picture check.
- Error and speed in engines other than Lamplight, our build of llama.cpp.

</details>

<details>
<summary><h2 id="can-i-check-this-or-make-my-own" style="display:inline">Can I check this, or make my own?</h2></summary>

Yes. The [WickTrim repo](https://github.com/MouseWurX/WickTrim) has [the code](https://github.com/MouseWurX/WickTrim/tree/main/src/wicktrim/scripts), [a guide to checking our work](https://github.com/MouseWurX/WickTrim/blob/main/docs/reproduce.md), and the plans and raw test scores, for [the 29.8 GB file](https://github.com/MouseWurX/WickTrim/tree/main/runs/nemochonk-2bit) and for [the other four sizes](https://github.com/MouseWurX/WickTrim/tree/main/runs/nemochonk-sizes). We've used it on four large models so far. A new kind of model may need extra work.

**Our measurements of this model are a dataset of their own:** [NemoChonk-95B-A7B-Mistral-5-Nano-Expert-and-Quantization-Statistics](https://huggingface.co/datasets/MouseWurX/NemoChonk-95B-A7B-Mistral-5-Nano-Expert-and-Quantization-Statistics). It has estimates of what each expert costs to remove for each kind of text, which experts work together, and real tests of layers, groups of parts and cut files. Use it to plan your own files.

</details>

<details>
<summary><h2 id="how-does-it-work" style="display:inline">How does it work?</h2></summary>

Some parts of a model matter more than others. WickTrim estimates which ones, gives them more space, and takes it from the parts that matter less. We corrected that by squeezing 8 of the 28 expert layers alone. The 40 GB file has no plan: every expert is stored the same way, so its gain is from the rounding. Then it searches for a better way to round the numbers. Nothing is cut out and nothing is retrained.

</details>

<details>
<summary><h2 id="which-papers-is-this-built-on" style="display:inline">Which papers is this built on?</h2></summary>

**The original model**

- We found no paper on Mistral 5 Nano. Mistral describe it in [their announcement](https://mistral.ai/news/mistral-5).

**How we make the files**

- **NariQ: Sub-3-Bit Quantization for Long-Horizon Agentic Tasks** (Doyeob Kim, Nari Labs, 2026; [arXiv 2611.26157](https://arxiv.org/abs/2611.26157)). Our planner grew from its idea of choosing a size for each part under a fixed total.
- **Model Compression with Exact Budget Constraints via Riemannian Manifolds**, known as RCO (Michael Helcig and Dan Alistarh, 2026; [arXiv 2605.00649](https://arxiv.org/abs/2605.00649), [code](https://github.com/IST-DASLab/RCO)). It chooses types under an exact file size, as our planner does.
- **Model-Preserving Adaptive Rounding**, known as YAQA (Albert Tseng, Zhaofeng Sun and Christopher De Sa, 2025; [arXiv 2505.22988](https://arxiv.org/abs/2505.22988)). Our estimate of what each part costs to shrink follows it, by looking at both what goes into a part and what comes out. For this model we kept only the diagonal of the output side, because the whole of it was too big.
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

- **Comment here:** [start a discussion on this page](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF/discussions/new), or [read what others said](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF/discussions). You need a free Hugging Face account.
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

Error here is the mean KL divergence from Mistral's release in its original MXFP4 form (the [53 GB GGUF from ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)), in pieces of 2,048 tokens. The charts and the table at the top use 32 pieces each of three fresh texts. The Wikipedia pieces are from April 2026, the C code is from zstd, libuv and LevelDB, and the other code is Python, Rust and TypeScript from Flask, ripgrep and Vue. This is every file we've scored on them. The Xylolabs rows not marked GSQ-RCO are [their regular files](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF), which use their own mix of llama.cpp's types. They don't say how those are rounded. We haven't scored llama.cpp's own recipe on this text yet.

| file | download | Wikipedia | C code | other code |
|---|---|---|---|---|
| Unsloth UD-IQ2_XXS | 26.8 GB | 0.263 | 0.336 | 0.246 |
| **ours, 27.3GB-IQ2_XXS** | 27.3 GB | **0.128** | **0.215** | **0.171** |
| Xylolabs GSQ-RCO IQ2_XXS | 28.2 GB | 0.133 | 0.838 | 0.526 |
| Xylolabs IQ2_XXS | 28.2 GB | 0.615 | 0.711 | 0.604 |
| **ours, 29.8GB-IQ2_XXS** | 29.8 GB | **0.114** | **0.200** | **0.160** |
| Xylolabs GSQ-RCO IQ2_XS | 32.4 GB | 0.087 | 0.725 | 0.406 |
| **ours, 34.0GB-IQ2_M** | 34.0 GB | **0.071** | **0.144** | **0.108** |
| Xylolabs GSQ-RCO IQ2_M | 37.0 GB | 0.056 | 0.517 | 0.294 |
| Unsloth UD-Q2_K_XL | 38.3 GB | 0.059 | 0.104 | 0.073 |
| **ours, 40.0GB-IQ3_XXS** | 40.0 GB | **0.032** | **0.076** | **0.057** |
| Xylolabs IQ3_XXS | 40.6 GB | 0.096 | 0.196 | 0.145 |
| Xylolabs GSQ-RCO IQ3_XXS | 41.4 GB | 0.037 | 0.079 | 0.060 |
| Unsloth UD-IQ3_XXS | 41.4 GB | 0.051 | 0.089 | 0.061 |
| Xylolabs GSQ-RCO IQ3_S | 44.2 GB | 0.023 | 0.054 | 0.042 |
| **ours, 45.9GB-IQ3_M** | 45.9 GB | **0.019** | **0.048** | **0.035** |
| Xylolabs GSQ-RCO Q3_K_XL | 49.8 GB | 0.008 | 0.015 | 0.012 |
| Unsloth UD-Q3_K_XL | 49.9 GB | 0.009 | 0.015 | 0.010 |

- The 27 GB file has the same experts as the 29.8 GB one. Its smaller parts are at 3 to 5 bits instead of 8.
- The 40 GB file has every expert at IQ3_XXS. A planned mix at 41 GB came out about level, so we kept the simpler, smaller file.

</details>

<details>
<summary><b>Our first test of the 29.8 GB file</b></summary>

The table below is our first test of the 29.8 GB file, over 16 pieces each of WikiText-2's test part and llama.cpp's own C and C++. To plan the 29.8, 34 and 46 GB files, we scored eight of the model's 28 expert layers on both of those texts, so trust the fresh scores more. "Same next word" means what it does at the top of this page. We also asked our file and the plain one 10 short questions, and had each write 4 long replies to see if it got stuck repeating itself.

| file | size | error, Wikipedia | same next word | error, code | same next word | questions right | replies that looped |
|---|---|---|---|---|---|---|---|
| **WickTrim, 29.8GB-IQ2_XXS** | 29.83 GB | **0.0944** | 88.1% | **0.1063** | 93.3% | 10 of 10 | 0 of 4 |
| Xylolabs GSQ-RCO IQ2_XXS | 28.21 GB | 0.1073 | 87.2% | 0.3100 | 87.8% | not asked | not asked |
| Unsloth UD-IQ2_XXS | 26.76 GB | 0.2418 | 81.0% | 0.1879 | 91.0% | not asked | not asked |
| our plan, before our rounding | 29.83 GB | 0.4651 | 73.5% | 0.3396 | 87.3% | not asked | not asked |
| plain IQ2_XXS experts, llama.cpp's rounding | 28.72 GB | 0.5854 | 70.5% | 0.3936 | 86.4% | 10 of 10 | 1 of 4 |

- **Don't read much into the gap to the plain file.** Plain 2-bit rounding is unusually weak on this model. The other makers' files are the fair comparison.
- Most of the gain is from our rounding. The plan alone took off 21% on Wikipedia text and 14% on code.
- One of the 4 long replies, a bash script, ran out of room before its answer, in our file and in the plain one. So the looping counts rest on three full replies each.
- Our 29.8 GB file writes at 89 tokens a second on one rented A100, level with the plain file. We didn't time the other makers' files in that run.
- In the 29.8 GB file the experts are at IQ2_XXS, IQ2_XS and IQ2_S, and everything else is at Q8_0 or higher. No expert was cut from any file.
- Xylolabs' and Unsloth's files were scored in an earlier run, on another A100, with the same texts and the same full model.
- We measured on [Lamplight](https://github.com/MouseWurX/lamplight), our build of llama.cpp. Other engines and real tasks are unproven in our lab, as we have yet to test.
- Part of the text we used to decide which parts matter, and to round, is private. You can't repeat that calculation exactly.

</details>

</details>

<details>
<summary><h2 id="checksums" style="display:inline">Checksums</h2></summary>

We renamed these files on 26 December 2026. Only the names changed, so a copy you already have is the same file. For a short time that day they had other names, starting with `Wicked-Nano5-95B-` or `Wicked-NemoChonk-Nano5-95B-A7B-`.

| file | sha256 starts | name before |
|---|---|---|
| 27.3GB-IQ2_XXS | `cf673af4b2ad217b` | WICK-27GB-R-IQ2_XXS |
| 29.8GB-IQ2_XXS | `88c26c57ef066eea` | WICK-2-R-IQ2_XXS |
| 34.0GB-IQ2_M | `9e50ddb010092b39` | WICK-34GB-R-IQ2_M |
| 40.0GB-IQ3_XXS | `dfd403ac7237483e` | WICK-40GB-R-IQ3_XXS |
| 45.9GB-IQ3_M | `060c175d1d2e8992` | WICK-46GB-R-IQ3_M |
| mmproj BF16 | `af82c4b56637172b` | new |
| mmproj Q8_0 | `2a7cdfab7904d52e` | new |

</details>

## Licence and credit

Built on [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp). The papers behind these files have [a section of their own](#which-papers-is-this-built-on), and our report credits everyone.

The model is Mistral's, and all credit for what it knows and does is theirs. Licence: [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md), as Mistral's model. What we changed is in [NOTICE](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF/blob/main/NOTICE). Large companies and businesses that host models need their own agreement with Mistral, so read it first.

