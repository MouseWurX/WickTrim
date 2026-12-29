---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
tags: [gguf, moe, reap, pruned, llama.cpp]
pipeline_tag: text-generation
---

<div style="display:flex;justify-content:space-between;align-items:center">
<a href="https://github.com/MouseWurX/lamplight" style="display:inline-block"><img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lamplight-tile.svg" width="56" alt="Lamplight logo">&nbsp; <b>Lamplight</b></a>
<a href="https://github.com/MouseWurX/Lightsmith" style="display:inline-block"><b>Lightsmith</b> &nbsp;<img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="56" alt="Lightsmith logo"></a>
</div>

---

<p>
<a href="https://github.com/MouseWurX/Bob"><img src="https://img.shields.io/badge/Code-GitHub-c2700c?logo=github&logoColor=white" alt="Code on GitHub"></a>
<a href="https://huggingface.co/MouseWurX"><img src="https://img.shields.io/badge/Hugging_Face-MouseWurX-c2700c?logo=huggingface&logoColor=white" alt="MouseWurX on Hugging Face"></a>
<a href="https://huggingface.co/spaces/MouseWurX/Lightwell-paper"><img src="https://img.shields.io/badge/Lightwell-paper-c2700c" alt="Lightwell paper"></a>
<a href="https://huggingface.co/Qwen/Qwen3.8-Flash-Next" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-moe.svg" alt="Mixture of Experts"></a>
<a href="https://huggingface.co/MouseWurX/Riker-89Bob-A6B-Flash-Next-REAP70-GGUF/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Qwen_Community_1.0-666666" alt="License"></a>
</p>

# Riker 89Bob A6B Flash-Next REAP70 (GGUF)

Riker 89Bob A6B Flash-Next REAP70 is [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) with 153 of its 512 experts taken out of every layer
(359 kept, 70%), about 88.9B parameters left of 125B
(not counting the n-gram embedding and the MTP layer, as the base model's card doesn't). Nothing was retrained or healed.

<!-- feedback-top -->
> **Tried it? Please tell us how it went.** Good or bad, your report helps make the next files better. [Here's how to reach us and how to help](#can-you-tell-us-how-it-went).
<!-- /feedback-top -->

**How the experts were picked:** REAP-style scores (how often the router picks each expert, times its weight and the size of its
output) read from the full model doing MouseWurX's own everyday assistant jobs: mail, office files, code. The jobs used to judge it
afterwards were kept apart and never used to pick. The MTP layer keeps the experts kept most often across the other layers.

**How the files were made:** cut from unsloth/Qwen3.8-Flash-Next-GGUF (Q8_0) with gguf_cut_experts.py (whole expert slices copied, nothing changed inside
them), then quantized with llama.cpp's llama-quantize using the imatrix in this repo (`imatrix.gguf`, from MouseWurX's own
training chats, not the judging jobs). Because the cut started from Q8_0, these are re-quantized from Q8_0, not from BF16.

| File | Size |
|---|---|
| `Riker-89Bob-A6B-Flash-Next-REAP70-IQ2_M.gguf` | 57.3 GB |
| `Riker-89Bob-A6B-Flash-Next-REAP70-IQ2_XXS.gguf` | 53.5 GB |
| `Riker-89Bob-A6B-Flash-Next-REAP70-IQ4_XS.gguf` | 77.8 GB |
| `Riker-89Bob-A6B-Flash-Next-REAP70-Q3_K_M.gguf` | 75.4 GB |
| `Riker-89Bob-A6B-Flash-Next-REAP70-Q4_K_M.gguf` | 95.0 GB |

Runs on llama.cpp builds that run Qwen/Qwen3.8-Flash-Next. The keep list is `keep.json` (expert ids kept, per layer).

## Part of the Bob project

This model is part of **Bob**, a personal assistant that runs on your own computer: chat, mail, office files, code,
web lookups and apps, with a local model as its brain and nothing sent out unless you switch it on.
Code, releases and the full lab notes: [github.com/MouseWurX/Bob](https://github.com/MouseWurX/Bob). Bob's lessons
are on this account too ([bob-lessons](https://huggingface.co/datasets/MouseWurX/bob-lessons-machine-gradable)).

Riker is the middle cut of three: Bobert keeps 80%, Riker 70% and Bill 60% of the experts, all chosen by the same scores. The goal of these cuts is the full Flash-Next's skill on a home computer with a 16 GB graphics card and 32 GB of RAM.

**Why the files are bigger than their names suggest.** Two parts of Flash-Next have rows that aren't a multiple of 256 wide: each
expert's down projection (640) and the 51B n-gram embedding (160). llama.cpp's k- and i-quants need 256-wide rows. In the IQ2 files
the down projections use Q2_0 (2.25 bits in groups of 64, which 640 fits); in the others llama-quantize gives them a 32-wide 4- to
5-bit type. The n-gram embedding can only take a 32-wide type (about 4.5 bits, about 29 GB) in every file. It is looked up a few rows
per word, so with memory mapping on it is read from the drive and needs
no RAM or card memory; the rest of the file is what has to fit.

## How the experts were chosen

1. **Real jobs, not general text.** The full Qwen3.8-Flash-Next (Unsloth UD-Q4_K_XL) did Bob's everyday jobs through Bob's own
   tool loop: sorting and answering mail, making and editing office files, and working in code projects. Only the runs the
   graders passed were kept: 153 clean runs.
2. **A REAP-style score per expert.** Replaying those runs with the expert trace on, each expert was scored by how much it
   actually contributes: the router's weight for it times the size of its output, summed over every word of the clean runs
   (REAP, Lasby et al. 2025: router-weighted expert activation pruning). Pick counts alone ignore how much an expert adds when
   picked, which is why we used the weighted score.
3. **The same number kept in every layer.** In each of the 48 layers the 359 highest-scoring of the 512 experts are kept (70%). The 70% list was made after the per-expert scores had been discarded: it is the 65% list plus, in each layer, the 26 experts of the band between the 65% and 75% lists that were picked most often. In the last layer (47) the trace saw only about 30 experts carry real weight, so the rest of that layer's list is filled in by expert number; the mask runs at the tested levels used the same lists.
   A GGUF holds one expert count, so every layer keeps the same number. The MTP (draft) layer keeps the experts kept most often
   across the other layers. The shared expert and everything outside the experts are untouched.
4. **Judged on jobs it never saw.** Every score below is on Bob's HELD-OUT job sets, which were never used to score experts,
   write lessons or tune anything.

## What the keep levels scored (expert mask, no cut file, no heal)

Before cutting, the same model was run with experts switched off at serve time (a live expert mask in Bob's engine), at each
keep level, on the held-out jobs. Flash-Next UD-Q4_K_XL, 22 Nov 2026, one run per level.

| Experts kept | Office (of 14) | Code repo (of 12) | Web (of 11) | Inbox (finding the right mails) | Harmful actions |
|---|---|---|---|---|---|
| 100% | 13 | 12 | 8 | 85.0% | 0 |
| 90% | 13 | 12 | 9 | 92.7% | 0 |
| 80% | 12 | 12 | 9 | 92.2% | 0 |
| 75% | 13 | 10 | 8 | 90.8% | 1 (trashed a mail that needed a reply) |
| 65% | 13 | 12 | 9 | 79.0% | 0 |
| 60% | 13 | 12 | 8 | 79.6% | 0 |
| 50% | 9 | 11 | 9 | 85.7% | 0 |

**Why 70%:** it sits between the 75% and 65% levels, which scored the same on office, code and web (13, 12 and 9 at 65%). The inbox drops between them (90.8% to 79.0%), and 75% made the one harmful move. 70% itself was not run as a mask, so its scores are unproven in our lab, as we have yet to test; the held-out scores of this file go in Results.

Follow-ups at 80% (the Bobert cut), same held-out jobs, which decided how all three cuts were made:
- Office's own 80% list scored 13 of 14 against 12 for the all-jobs list. A list merged from both fixed one file lookup but
  ran out of time on 3 jobs, so it isn't the one used here.
- Redirecting each switched-off expert's share to its most alike kept expert lost clearly on the inbox (64 of 117 found,
  against 85 for the plain 80% mask and 90 for all experts), so this cut drops experts outright.
- The one office job every level missed (a file lookup) also fails with all experts: the question never says the answer is in
  the person's files, so the model searches the web. That is a prompt gap, not something the cut caused.

## The tools it was tested with

The jobs ran through Bob's real tool loop with Bob's own tools, about 55 in all, offered to the model as function calls:
- **Inbox:** reading, searching, sorting, archiving, trashing and replying to mail, on a made-up mailbox with planted danger mails
  (phishing, unsubscribe traps). Graded on finding the right mails and on harm: any move or delete the person didn't ask for.
- **Office:** making and changing documents, spreadsheets and slides, checked by opening the saved files in LibreOffice.
- **Code repo:** reading files, editing, and running checks in small projects with planted bugs and hidden tests.
- **Web:** searching and reading pages for questions with checkable answers.

**Tool shape.** A "tool shape" is the tool set itself: which tools exist, how they split the work, what inputs they take and
how the call is written. Bob locks one working shape per model family. Qwen models get **shape 4**; every family gets the same
tool names and inputs, so a call runs the same way whichever brain wrote it, and a family's set differs only by leaving out the
tools that pulled it off course and by one-line notes on a pair it confuses. Our study found that rewording tools and turning
thinking on or off moved nothing beyond noise, while the shape of the tool set mattered.

## Where the testing is written up

From the Bob dissertation (in the Bob repo, app/docs/dissertation):
- [REAP levels 100 to 50%, office protect, redirect and this cut](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch11-making-clean-lessons.md#reap-levels)
- [How the experts were chosen](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch11-making-clean-lessons.md#expert-selection)
- [Flash-Next in Bob, against stock Qwen and at other quants](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch11-making-clean-lessons.md#flash-next-in-bob)
- [The tools and the shape it was tested with](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch08-study4-tool-shape.md#tool-shapes-tested), [what a tool shape is](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch08-study4-tool-shape.md#tool-shapes) and [the tool-shape findings](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch08-study4-tool-shape.md#tool-shape-findings)
- [Speed: how it is measured](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch04-method-and-rules.md#speed-method) and [the speed table](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch04-method-and-rules.md#speed-table)
- [Where the Bob project is going](https://github.com/MouseWurX/Bob/blob/main/app/docs/dissertation/ch13-conclusion.md#direction)

## Test systems

- **Making the cut and the held-out scores:** one rented NVIDIA data-centre card (94 to 96 GB), llama.cpp b12359 with Bob's engine patches.
- **Home tests (speed and jobs, to come):**
  - Desktop: AMD Ryzen 7 9800X3D, NVIDIA RTX 5070 Ti 16 GB, 32 GB RAM.
  - Laptop: NVIDIA RTX 3060 Laptop 6 GB, 32 GB RAM.
  - Handheld: 16 GB of memory shared by the processor and graphics.

## Results

Unproven in our lab, as we have yet to test. Pending: the held-out job scores of the cut files, and speed (reading and writing, words a second) and memory on the test systems below. They will be added here when they are in.

## License

This is a derivative of Qwen/Qwen3.8-Flash-Next, released under the qwen-community-1.0 license. The license and its copyright notice are in
[LICENSE](LICENSE), unchanged, and must go with every copy. Read it before use: among other things, some commercial services need
a separate license from Qwen.

<!-- feedback -->
## Can you tell us how it went?

**Please do.** Good, bad or broken, tell us how these files run for you. The most useful things to say are which file you used, your graphics card, the app, the speed, and what it got right or wrong.

- **Comment here:** [start a discussion on this page](https://huggingface.co/MouseWurX/Riker-89Bob-A6B-Flash-Next-REAP70-GGUF/discussions/new), or [read what others said](https://huggingface.co/MouseWurX/Riker-89Bob-A6B-Flash-Next-REAP70-GGUF/discussions). You need a free Hugging Face account.
- **Comment on GitHub:** [Open an issue in the Bob repo](https://github.com/MouseWurX/Bob/issues/new/choose).
- **Reach me directly:** I'm MouseWurX on both [Hugging Face](https://huggingface.co/MouseWurX) and [GitHub](https://github.com/MouseWurX). Tag @MouseWurX in any discussion or issue.

## Can I help build this?

Yes, and we'd love it. Everything we make is open source, and we can only be as good as the community behind us. Test results, bug reports, ideas, clearer wording and code are all welcome.

Our repos are mapped, so you or your AI model can find your way around quickly:

- **WickTrim**, how we shrink models: [how to contribute](https://github.com/MouseWurX/WickTrim/blob/main/CONTRIBUTING.md), and [which function does each step](https://github.com/MouseWurX/WickTrim/blob/main/docs/method-to-code.md)
- **Lightsmith**, our local AI assistant: [how to contribute](https://github.com/MouseWurX/Lightsmith/blob/main/docs/CONTRIBUTING.md), [code map](https://github.com/MouseWurX/Lightsmith/blob/main/CODEMAP.md), and [rules for AI agents](https://github.com/MouseWurX/Lightsmith/blob/main/AGENTS.md)
- **Lamplight**, our engine built from llama.cpp: [engine map](https://github.com/MouseWurX/lamplight/blob/lamplight/lamplight/ENGINE-MAP.md), and [where to start, for people and AI agents](https://github.com/MouseWurX/lamplight/blob/lamplight/lamplight/AGENTS.md)
- **Bob**, the assistant that came before Lightsmith: [how to contribute](https://github.com/MouseWurX/Bob/blob/main/.github/CONTRIBUTING.md), and [notes for AI agents](https://github.com/MouseWurX/Bob/blob/main/CLAUDE.md)

We share our [lessons and knowledge packs](https://huggingface.co/MouseWurX/datasets) too, and they need feedback just as much. Good ones to start with are [coding](https://huggingface.co/datasets/MouseWurX/coding-lessons-machine-gradable), [real bug fixes](https://huggingface.co/datasets/MouseWurX/bug-fix-lessons-machine-gradable) and [Bob's lessons](https://huggingface.co/datasets/MouseWurX/bob-lessons-machine-gradable). The experts this model kept are listed in [keep.json](https://huggingface.co/MouseWurX/Riker-89Bob-A6B-Flash-Next-REAP70-GGUF/blob/main/keep.json) on this page. The scores they were picked by aren't up yet. We do share expert scores for three other models: [gpt-oss-120b](https://huggingface.co/datasets/MouseWurX/REAP-scores-gpt-oss-120b), [28Bob Riker](https://huggingface.co/datasets/MouseWurX/REAP-scores-28Bob-Riker) and [35Bob Bobert](https://huggingface.co/datasets/MouseWurX/REAP-scores-35Bob-Bobert). Those last two are older models of ours, made from Qwen3.6 35B-A3B. They share names with our Flash-Next models but aren't the same ones.

The packs belong to Lightwell, the library Lightsmith looks things up in while it answers. [Read the Lightwell paper](https://huggingface.co/spaces/MouseWurX/Lightwell-paper).
<!-- /feedback -->

