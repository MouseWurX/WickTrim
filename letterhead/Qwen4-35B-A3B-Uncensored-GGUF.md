---
license: apache-2.0
base_model: OpenUncensored/Qwen4-35B-A3B-Uncensored
base_model_relation: quantized
tags: [gguf, qwen4, uncensored, abliterated, moe]
pipeline_tag: text-generation
---

<div style="display:flex;justify-content:space-between;align-items:center">
<a href="https://github.com/MouseWurX/lamplight" style="display:inline-block"><img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lamplight-tile.svg" width="56" alt="Lamplight logo">&nbsp; <b>Lamplight</b></a>
<a href="https://github.com/MouseWurX/Lightsmith" style="display:inline-block"><b>Lightsmith</b> &nbsp;<img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="56" alt="Lightsmith logo"></a>
</div>

---

<p>
<a href="https://huggingface.co/MouseWurX"><img src="https://img.shields.io/badge/Hugging_Face-MouseWurX-c2700c?logo=huggingface&logoColor=white" alt="MouseWurX on Hugging Face"></a>
<a href="https://huggingface.co/spaces/MouseWurX/Lightwell-paper"><img src="https://img.shields.io/badge/Lightwell-paper-c2700c" alt="Lightwell paper"></a>
<a href="#can-it-see-pictures" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-vision.svg" alt="Capable of Vision"></a>
<a href="https://huggingface.co/Qwen/Qwen4-35B-A3B" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-moe.svg" alt="Mixture of Experts"></a>
<a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache--2.0-666666" alt="License"></a>
</p>

# Qwen4-35B-A3B-Uncensored GGUF

GGUF builds of [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) (revision `5b438b3`), the refusal-ablated
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). All credit for the model goes to OpenUncensored and the Qwen team;
see their card for how it was made and how it scores.

I saw it released and thought I'd better get it quantized immediately.

**Release times**

| what | date and time (UTC) |
|---|---|
| Qwen announced the original Qwen 4 | December 4, 2026, 02:06 ([Qwen's post](https://x.com/Alibaba_Qwen/status/2128672205282435077)) |
| OpenUncensored's version on Hugging Face | December 4, 2026, 03:10 ([upload history](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/commits/main)) |
| Our first file | December 4, 2026, 04:47 ([upload history](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/commits/main)) |
| All our sizes up | December 4, 2026, 06:18 |

Files can be uploaded before a page opens to everyone.

<!-- feedback-top -->
> **Tried it? Please tell us how it went.** Good or bad, your report helps make the next files better. [Here's how to reach us and how to help](#can-you-tell-us-how-it-went).
<!-- /feedback-top -->

<details>
<summary><h2 id="which-file-should-i-download" style="display:inline">Which file should I download?</h2></summary>

Pick the biggest one that fits your graphics card and ordinary memory together, with some room to spare for the chat.

| one file | download | or in pieces | |
|---|---|---|---|
| [`Qwen4-35B-A3B-Uncensored-BF16.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-BF16.gguf?download=true) | 112.8 GB | [piece 1](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-BF16-00001-of-00003.gguf?download=true), [piece 2](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-BF16-00002-of-00003.gguf?download=true), [piece 3](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-BF16-00003-of-00003.gguf?download=true) | full BF16 |
| [`Qwen4-35B-A3B-Uncensored-Q8_0.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q8_0.gguf?download=true) | 60.0 GB | [piece 1](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf?download=true), [piece 2](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf?download=true) |  |
| [`Qwen4-35B-A3B-Uncensored-Q6_K.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q6_K.gguf?download=true) | 51.3 GB | [piece 1](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q6_K-00001-of-00002.gguf?download=true), [piece 2](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q6_K-00002-of-00002.gguf?download=true) | with Unsloth's imatrix |
| [`Qwen4-35B-A3B-Uncensored-Q5_K_M.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q5_K_M.gguf?download=true) | 41.0 GB |  | with Unsloth's imatrix |
| [`Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf?download=true) | 36.1 GB |  | with Unsloth's imatrix |
| [`Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf?download=true) | 31.0 GB |  | with Unsloth's imatrix |
| [`Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf?download=true) | 28.9 GB |  | with Unsloth's imatrix |

The one file and the pieces hold the same model, so take only one. If you take the pieces, keep them in one folder and load the first. To ask about pictures, download [a picture reader (mmproj)](#can-it-see-pictures) as well.

<details>
<summary><b>Details</b></summary>

The imatrix is `imatrix_unsloth.gguf_file` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `baa46a4`.

Converted with the Lamplight converter (llama.cpp fork, commit `8465b72`, arch `qwen4exp`). The n-gram table and the MTP head
are inside each file; keep the table in RAM with `-ot per_layer_token_embd=CPU`.

</details>

</details>

## How good is the original model?

**These are regular Qwen 4's scores, from the benchmark makers. They are not the uncensored version's.** We haven't run the uncensored version, or our files, on these tests, and taking out refusals can change how a model scores.

![Scores of the original models, not our files. Qwen4 35B-A3B: a light all-rounder, second to Glimmer at its size. General ability: Mistral 5 Nano 157.43, Muse Glimmer 1.5 156.81, Inkling 2 Mini 150.96, Qwen4 35B-A3B 150.88, Qwen3.8 27B 150.7, Qwen3.6 27B 146.67, Gemma 4 31B 145.85, Qwen3.6 35B-A3B 143.91, Qwen3.5 35B-A3B 143.87, Gemma 4 26B-A4B 141.17. Real work, overall: Mistral 5 Nano 64.55, Muse Glimmer 1.5 61.18, Qwen4 35B-A3B 57.36, Inkling 2 Mini 52.9. Coding: Mistral 5 Nano 61.5, Muse Glimmer 1.5 55.6, Qwen4 35B-A3B 53.1, Inkling 2 Mini 46.4. Long jobs on its own: Mistral 5 Nano 39.5, Muse Glimmer 1.5 37, Qwen4 35B-A3B 24.7, Inkling 2 Mini 18.9. Research: Muse Glimmer 1.5 81.3, Qwen4 35B-A3B 77.5, Inkling 2 Mini 71.8, Mistral 5 Nano 68.4. Using a web browser: Mistral 5 Nano 58, Qwen4 35B-A3B 49.9, Muse Glimmer 1.5 48.4, Inkling 2 Mini 35.7. Very hard maths: Mistral 5 Nano 77.54, Muse Glimmer 1.5 74.74, Qwen4 35B-A3B 49.47, Inkling 2 Mini 41.05, Gemma 4 31B 40, Qwen3.6 27B 35.09, Qwen3.6 35B-A3B 20.35. Facts from memory: Mistral 5 Nano 14.7, Qwen4 35B-A3B 12.9, Muse Glimmer 1.5 12.5, Gemma 4 31B 10.9, Qwen3.8 27B 9.7, Inkling 2 Mini 8.6.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-qwen4-plain.svg)

Scores: [Epoch AI](https://epoch.ai/data) (downloaded 26 December 2026) and [LiveBench 2.0](https://livebench.ai) (16 December 2026), both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We drew the chart.

**Arena's agent score.** This one comes from people's real tasks, not a fixed test.

![Scores of the original models, not our files. Qwen4 35B-A3B: Arena's top agent score near its size. Agent work, overall: Hy4.1 Flash 1106, Qwen4 35B-A3B 1090.17, Mistral 5 Nano 1084.8, Qwen3.8 27B 1037.16, Inkling 2 Mini 1007.36. Agent coding: Hy4.1 Flash 1147, Mistral 5 Nano 1113.69, Qwen4 35B-A3B 1100.07, Inkling 2 Mini 1056.27, Qwen3.8 27B 1054.13. Agent office work: Hy4.1 Flash 1124, Qwen4 35B-A3B 1104.16, Mistral 5 Nano 1091.28, Qwen3.8 27B 1038.11, Inkling 2 Mini 1024.73.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-arena-qwen4-plain.svg)

Scores: [Arena](https://arena.ai), Agent Arena board of 23 December 2026. They come from its data file ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), except Hy4.1 Flash, read from its page on arena.ai. We drew this chart too.

<details>
<summary><h2 id="how-do-i-run-it" style="display:inline">How do I run it?</h2></summary>

These files use the `qwen4exp` architecture. An engine without Qwen 4 support will refuse them ("unknown model architecture").
Build the same Lamplight commit they were made with:

```
git clone https://github.com/mousewurx/lamplight && cd lamplight && git checkout 8465b72d3e42896f3de3e13d0ff3b6f288774307
cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-server
./build/bin/llama-server -m Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf -ot per_layer_token_embd=CPU -c 32768 -ngl 99 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

If you took the pieces, point `-m` at the `-00001-of-0000N.gguf` one. Newer llama.cpp runs them too. We tried the
BF16, Q8_0 and Q6_K single files on its commit `d5805a31`, each with the smaller picture reader: three short questions and two pictures.

**Qwen's recommended settings,** for the original model

Thinking on, as in the command above: temperature 1.0, top-p 0.95, top-k 20. Thinking off: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5. Don't use `--mlock`.

</details>

<details>
<summary><h2 id="can-it-see-pictures" style="display:inline">Can it see pictures?</h2></summary>

Yes, if you also download one extra file from this page, the vision file (mmproj). Add it to the command:

    --mmproj mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf

| vision file | download | |
|---|---|---|
| [`mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf?download=true) | 0.9 GB | full quality |
| [`mmproj-Qwen4-35B-A3B-Uncensored-Q8_0.gguf`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Uncensored-Q8_0.gguf?download=true) | 0.6 GB | smaller, for when room is tight |

You only need one, and it works with every size on this page. Leave room for it on your graphics card, a little more than its own size. It's Qwen's own vision part: we compared it with the one in the Uncensored model, and they are the same, byte for byte.

We tried the Q3_K_M file with five pictures: coloured shapes, a receipt, a bar chart, a newspaper front page and a screenshot of code. In llama.cpp b13683 it read 5 of 5 correctly with each vision file. That's a quick check, not a benchmark.

</details>

<details>
<summary><h2 id="what-is-not-checked-yet" style="display:inline">What is not checked yet?</h2></summary>

- How far each size strays from the full model.
- How well any size does on real jobs.
- Speed and memory on home cards.

</details>

<details>
<summary><h2 id="can-i-check-this-or-make-my-own" style="display:inline">Can I check this, or make my own?</h2></summary>

**Our measurements of this model are a dataset of their own:** [Qwen4-35B-A3B-Expert-and-Quantization-Statistics](https://huggingface.co/datasets/MouseWurX/Qwen4-35B-A3B-Expert-and-Quantization-Statistics). It has estimates of what each part costs to shrink and each expert costs to remove, and which experts work together, all measured on this Uncensored version. Its importance matrix and its tests of cut files are from Qwen's original. We didn't use any of it to make the files on this page. Use it to plan your own.

</details>

<!-- feedback -->

## Can you tell us how it went?

**Please do.** Good, bad or broken, tell us how these files run for you. The most useful things to say are which file you used, your graphics card, the app, the speed, and what it got right or wrong.

- **Comment here:** [start a discussion on this page](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/discussions/new), or [read what others said](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF/discussions). You need a free Hugging Face account.
- **Comment on GitHub:** [Open an issue in the Lamplight repo](https://github.com/MouseWurX/lamplight/issues/new), the engine these files were made with.
- **Reach me directly:** I'm MouseWurX on both [Hugging Face](https://huggingface.co/MouseWurX) and [GitHub](https://github.com/MouseWurX). Tag @MouseWurX in any discussion or issue.

<details>
<summary><h2 id="can-i-help-build-this" style="display:inline">Can I help build this?</h2></summary>

Yes, and we'd love it. Everything we make is open source, and we can only be as good as the community behind us. Test results, bug reports, ideas, clearer wording and code are all welcome.

Our repos are mapped, so you or your AI model can find your way around quickly:

- **Lightsmith**, our local AI assistant: [how to contribute](https://github.com/MouseWurX/Lightsmith/blob/main/docs/CONTRIBUTING.md), [code map](https://github.com/MouseWurX/Lightsmith/blob/main/CODEMAP.md), and [rules for AI agents](https://github.com/MouseWurX/Lightsmith/blob/main/AGENTS.md)
- **Lamplight**, our engine built from llama.cpp: [engine map](https://github.com/MouseWurX/lamplight/blob/lamplight/lamplight/ENGINE-MAP.md), and [where to start, for people and AI agents](https://github.com/MouseWurX/lamplight/blob/lamplight/lamplight/AGENTS.md)
- **Bob**, the assistant that came before Lightsmith: [how to contribute](https://github.com/MouseWurX/Bob/blob/main/.github/CONTRIBUTING.md), and [notes for AI agents](https://github.com/MouseWurX/Bob/blob/main/CLAUDE.md)

We share our [lessons and knowledge packs](https://huggingface.co/MouseWurX/datasets) too, and they need feedback just as much. Good ones to start with are [coding](https://huggingface.co/datasets/MouseWurX/coding-lessons-machine-gradable), [real bug fixes](https://huggingface.co/datasets/MouseWurX/bug-fix-lessons-machine-gradable) and [Bob's lessons](https://huggingface.co/datasets/MouseWurX/bob-lessons-machine-gradable).

The packs belong to Lightwell, the library Lightsmith looks things up in while it answers. [Read the Lightwell paper](https://huggingface.co/spaces/MouseWurX/Lightwell-paper).

</details>
<!-- /feedback -->

