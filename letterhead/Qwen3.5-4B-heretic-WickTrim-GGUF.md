---
base_model: tvall43/Qwen3.5-4B-heretic
tags: [gguf, quantization, wicktrim]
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
<a href="https://huggingface.co/spaces/MouseWurX/Lightwell-paper"><img src="https://img.shields.io/badge/Lightwell-paper-c2700c" alt="Lightwell paper"></a>
<a href="https://huggingface.co/Qwen/Qwen3.5-4B" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-dense.svg" alt="Dense"></a>
<a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache--2.0-666666" alt="License"></a>
</p>

# Qwen3.5-4B-heretic WickTrim test builds (research files)

**[Read the WickTrim paper](https://huggingface.co/spaces/MouseWurX/WickTrim-paper)** and **[the Lightwell paper](https://huggingface.co/spaces/MouseWurX/Lightwell-paper)**, on the library our assistant looks things up in.

**[Get the WickTrim method and tools (GitHub)](https://github.com/MouseWurX/WickTrim)**. The tools write standard llama.cpp types. The files here are from the earlier trellis form and were not made with them.


**Release times**

| what | date and time (UTC) |
|---|---|
| Qwen announced the original Qwen 3.5 4B | March 2, 2026, 13:18 ([Qwen's post](https://x.com/Alibaba_Qwen/status/2028460046510965160)) |
| The heretic version on Hugging Face | March 3, 2026, 04:41 ([upload history](https://huggingface.co/tvall43/Qwen3.5-4B-heretic/commits/main)) |
| Our first WickTrim file | December 3, 2026, 03:03 ([upload history](https://huggingface.co/MouseWurX/Qwen3.5-4B-heretic-WickTrim-GGUF/commits/main)) |
| All our files up | December 3, 2026, 04:01 |
| Our page opened to everyone | December 8, 2026, about 06:00 |

Files can be uploaded before a page opens to everyone.

> **These files do not run on stock llama.cpp, LM Studio, Ollama or other llama.cpp-based apps.**
> They are research builds from WickTrim's earlier trellis form (2 Dec 2026). Most of their weight tensors use
> Lamplight's own tensor types (trellis codes and other Lamplight-only types), so only
> [Lamplight](https://github.com/MouseWurX/Lamplight), our llama.cpp-based engine, can read them. Other apps will
> refuse to load them or report an unknown tensor type.
>
> They are kept so the results can be checked, not for everyday use. WICK-2, WICK-1.6 and NARIQ-2
> loaded and answered correctly on Lamplight commit 2908ea7 (21 Dec 2026, on CPU). The other three files, and running
> on a graphics card, haven't been tested yet. New WickTrim files will use standard llama.cpp types.

Kept for comparison from the WickTrim test run of 2 Dec 2026 (L40S pod). All six are GGUF builds of tvall43/Qwen3.5-4B-heretic, scored on Bob's held-out jobs (mail, office, repo, web).

| File | What it is |
|---|---|
| NARIQ-2-IQ2_XXS.gguf | NARIQ coding, about 2 bits a weight |
| NARIQ-1.6-IQ1_M.gguf | NARIQ coding, about 1.6 bits a weight |
| WICK-2-IQ2_XXS.gguf | WickTrim coding, about 2 bits a weight |
| WICK-1.6-IQ1_M.gguf | WickTrim coding, about 1.6 bits a weight |
| HEAL-WICK-2-IQ2_XXS.gguf | WICK-2 after the heal step |
| HEAL-WICK-1.6-IQ1_M.gguf | WICK-1.6 after the heal step |

Each `.base` file names the stock quant the build was compared against (STOCK-IQ2_XXS for size 2, STOCK-IQ1_M for size 1.6). Those stock quants and the Q8 "FRAME" ceiling aren't stored here because they can be remade from the base model. `keep-sha256.txt` lists checksums.

Each file name carries the stock quant type it is sized against (IQ2_XXS for size 2, IQ1_M for size 1.6), so Hugging Face can list the variants. Renamed 21 Dec 2026; the files are unchanged (same sha256).
