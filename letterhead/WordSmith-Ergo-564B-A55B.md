---
license: other
license_name: amazon-ergo-open-weights-license
license_link: https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/blob/main/LICENSE.md
base_model: HumanjavaEnterprises/Ergo-upstream-GGUF
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language: [en]
tags: [gguf, ergo, amazon, moe, expert-pruning, creative-writing, prose, llama.cpp]
---

<div style="display:flex;justify-content:space-between;align-items:center">
<a href="https://github.com/MouseWurX/lamplight" style="display:inline-block"><img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lamplight-tile.svg" width="56" alt="Lamplight logo">&nbsp; <b>Lamplight</b></a>
<a href="https://github.com/MouseWurX/Lightsmith" style="display:inline-block"><b>Lightsmith</b> &nbsp;<img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="56" alt="Lightsmith logo"></a>
</div>

---

<p>
<a href="https://huggingface.co/MouseWurX"><img src="https://img.shields.io/badge/Hugging_Face-MouseWurX-c2700c?logo=huggingface&logoColor=white" alt="MouseWurX on Hugging Face"></a>
<a href="https://github.com/MouseWurX/Lightsmith"><img src="https://img.shields.io/badge/Code-Lightsmith_on_GitHub-c2700c?logo=github&logoColor=white" alt="Lightsmith on GitHub"></a>
<a href="https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF"><img src="https://img.shields.io/badge/Quantized_by-HumanjavaEnterprises-c2700c" alt="Quantized by HumanjavaEnterprises"></a>
<a href="https://huggingface.co/spaces/MouseWurX/Lightwell-paper"><img src="https://img.shields.io/badge/Lightwell-paper-c2700c" alt="Lightwell paper"></a>
<a href="#can-it-see-pictures" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-text-only.svg" alt="Text Only"></a>
<a href="https://huggingface.co/Amazon-FMR/Ergo" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-moe.svg" alt="Mixture of Experts"></a>
<a href="https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/blob/main/LICENSE.md"><img src="https://img.shields.io/badge/License-Amazon_Ergo_open_weights-666666" alt="License"></a>
</p>

# WordSmith Ergo

### 128 of 256 experts, picked for fiction, essays and long pieces of writing

This is [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) with half of its experts left in. It's a REAP-style expert-pruned file: whole experts were removed, chosen by how strongly the model calls on them and how much they add. We kept the ones it leans on most for fiction, essays and articles, and long pieces of writing. The model goes from 285.0 GB to 154.7 GB.

**We didn't quantize this model.** The quant is [HumanjavaEnterprises' IQ2_XXS file](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF), made from Amazon's original, and all credit for it is theirs. We only chose which experts stay and removed the rest. Every part we kept is copied exactly as they made it, so if the cut broke something, that's on us, not them. This is our own version, not an official Amazon or HumanjavaEnterprises release.

**Release times**

| what | date and time (UTC) |
|---|---|
| Amazon's original on Hugging Face | December 1, 2026, 17:33 ([upload history](https://huggingface.co/Amazon-FMR/Ergo/commits/main)) |
| HumanjavaEnterprises' quant, the file we started from | December 3, 2026, 05:32 ([upload history](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF/commits/main)) |
| Our file | December 29, 2026, 10:07 ([upload history](https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/commits/main)) |

Files can be uploaded before a page opens to everyone.

<!-- feedback-top -->
> **Tried it? Please tell us how it went.** Good or bad, your report helps make the next files better. [Here's how to reach us and how to help](#can-you-tell-us-how-it-went).
<!-- /feedback-top -->

<details open>
<summary><h2 id="recommended-settings" style="display:inline">Recommended settings</h2></summary>

**Temperature 0.7, top_p 0.9.** These are ours for this file, not Amazon's (1.0 and 0.99). At Amazon's settings, 3 of 16 replies started with broken text or lost the task. At ours, none of 16 did.

This is the command as we tested it, with reasoning off:

    llama-server -m WordSmith-Ergo-564B-A55B-154.7GB-IQ2_XXS.gguf --jinja -c 32768 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0 --chat-template-kwargs '{"enable_thinking":false}'

**Reasoning:** all our findings are with it off. On is untested, so we can't say which is better. Ergo has it on by default: to try it, leave out the `--chat-template-kwargs` part.

</details>

<details open>
<summary><h2 id="what-we-found" style="display:inline">What we found</h2></summary>

All of this is with reasoning off. On is untested.

- **Good at:** stories, dialogue, essays and poems. They read smoothly and stayed on the task.
- **Facts:** it makes them up with confidence. Asked about one city, it listed the sights of another. Use it for writing, not for looking things up.
- **Names:** in one story it kept misspelling a character's name.
- **Speed:** 24.6 tokens a second on Lamplight, on a rented computer with one RTX PRO 6000 card and 188 GB of ordinary memory.

[The test and its numbers are further down](#how-does-it-do-in-tests).

</details>

<details>
<summary><h2 id="which-file-should-i-download" style="display:inline">Which file should I download?</h2></summary>

There's one file, and it's all you need.

| file | download | what it needs |
|---|---|---|
| [`WordSmith-Ergo-564B-A55B-154.7GB-IQ2_XXS.gguf`](https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/resolve/main/WordSmith-Ergo-564B-A55B-154.7GB-IQ2_XXS.gguf?download=true) | 154.7 GB | about 165 GB of graphics memory and ordinary memory together (worked out from its size, not measured) |

**Take this one if** you want Ergo for writing and the whole model does not fit. **Take [HumanjavaEnterprises' whole file](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF) if** you have room for 285 GB, or you want a bit of everything.

</details>

## Which experts did we keep, and why?

**What we claim:** this file keeps a high share of the experts the whole model reached for on the kinds of text we picked from. The table shows how high. **What we don't claim:** a low KL divergence (KLD), which measures how far a file's next-word choices drift from the whole model's. We only made a small estimate while choosing, not a real measurement. With half of the experts gone, expect it to drift.

**Whose texts chose the experts:** mostly other people's public collections: novels from Project Gutenberg, stories from WritingPrompts, long pieces from LongWriter-6k, articles from English Wikipedia and ordinary chats from OpenAssistant. To those we added the whole model's own replies to everyday prompts we wrote. [The full list is below](#which-texts-chose-the-experts).

Ergo has 256 experts in each of 63 layers and uses 8 of them for each word. Different kinds of work lean on different experts, so we counted which ones it really uses and kept the 128 that carry the most in each layer. The counts and this file's list are in [our Ergo statistics dataset](https://huggingface.co/datasets/MouseWurX/Ergo-1.1T-A55B-Expert-and-Quantization-Statistics).

For this table we picked from half of the texts and measured on the other half. The file's own list uses all of them.

| kind of text | its choices that are kept | share of the work those experts did |
|---|---|---|
| **Fiction** | **87%** | **90%** |
| **Essays and articles** | **81%** | **84%** |
| **Long pieces to order** | **91%** | **93%** |
| **Ergo's own writing** | **92%** | **94%** |
| **Ordinary chat** | **84%** | **87%** |
| **Short everyday chats** | **84%** | **86%** |
| **Ergo's own everyday replies** | **88%** | **90%** |
| **How replies open** | **89%** | **not measured** |
| Engineering | 68% | 70% |
| Lean proofs | 45% | 43% |
| Maths | 52% | 50% |
| Ergo's own maths, science and engineering answers | 71% | 71% |
| Science | 65% | 67% |
| A random choice of the same size | 50% | about 50% |

The ones in bold are what we picked for. The others were only measured, to see what this pick costs them. When the model wants an expert that's gone, it uses its next choice. This shows how much is still there, not how good the answers are. [The quick test is further down](#how-does-it-do-in-tests).

<details>
<summary><b>Why we picked them this way</b></summary>

- **By REAP's measurement, added up.** Each time an expert is called, we multiply the router's weight by the size of what the expert adds. REAP averages that over the calls. We add it up, so an expert that's called often counts for more.
- **How replies open is counted by itself:** the marks that start every reply and its first words. They are so few that our first lists hardly counted them, and with those lists the whole model started some replies with stray control codes. So we read many short chats and counted their openings apart, by how often each expert is called.
- **15% of the pick is for those openings.** Of the rest, a quarter comes from chat. What is left is shared by the model's own replies (half) and the other kinds (half, equally).
- **We compared two ways of picking on the whole model** and took the one whose next words stayed closer to it on texts it hadn't picked from. Before it went up, the finished file also had to write 16 real replies to its own kind of work. At most one could turn to gibberish.
- **Layer by layer.** Every layer keeps exactly 128, because the file format needs the same number in each.
- **The questions we test with never helped pick.** They're kept apart, so the test stays fair.
- **It's a small count:** the table below shows how many texts, of up to 3,000 tokens each. Counts can also miss an expert that's rarely called but matters a lot when it is.

</details>

<details>
<summary><h2 id="which-texts-chose-the-experts" style="display:inline">Which texts chose the experts?</h2></summary>

| kind | where the texts come from | licence | texts | tokens |
|---|---|---|---|---|
| Essays and articles | wikimedia/wikipedia 20231101.en | CC BY-SA 3.0 | 12 | 26,929 |
| Fiction | common-pile/project_gutenberg_filtered | public domain | 13 | 32,715 |
| Long pieces to order | zai-org/LongWriter-6k | Apache-2.0 | 9 | 18,902 |
| Ordinary chat | OpenAssistant/oasst2 | Apache-2.0 | 8 | 16,933 |
| Fiction | euclaise/writingprompts | MIT (label) | 5 | 9,123 |
| Short everyday chats | OpenAssistant/oasst2 | Apache-2.0 | 51 | 18,504 |
| Ergo's own writing | the whole model's own replies to everyday prompts we wrote | written for this count | 16 | 4,708 |
| Ergo's own everyday replies | the whole model's own replies to everyday prompts we wrote | written for this count | 16 | 2,304 |

The pages: [our Lean and maths lessons](https://huggingface.co/datasets/MouseWurX/lean-and-math-lessons-machine-gradable), [Project Gutenberg, from the Common Pile](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered), [WritingPrompts](https://huggingface.co/datasets/euclaise/writingprompts), [LongWriter-6k](https://huggingface.co/datasets/zai-org/LongWriter-6k), [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and [OpenAssistant's oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2). Not all of them were used for this file; the table says which. The texts were only read to count experts. The model wasn't trained on them.

</details>

## How good is the original model?

**These are the original, full-size model's scores, from the benchmark makers. They are not this file's scores.** We haven't run these tests on our file, and with half the experts gone its scores will differ.

![Scores of the original models, not our file. Amazon Ergo: near the top here at coding and long jobs. General ability: Kimi K3.1 Pro 161.08, Mistral 5 Flash 160.13, DeepSeek 1017 158.75, Inkling 2 Small 158.46, GLM-5.4 157.52, Mistral 5 Nano 157.43, Ergo 157.22, Muse Glimmer 1.5 156.81, GLM-5.3 Flash 153.42. Real work, overall: DeepSeek 1214 70.24, Mistral 5 Flash 69.97, DeepSeek 1017 67.61, Kimi K3.1 Pro 66.28, GLM-5.4 66.09, Mistral 5 Nano 64.55, MiMo-V2.6 Pro 62.23, Inkling 2 Small 61.34, MiniMax-M3.1 Flash 61.22, Muse Glimmer 1.5 61.18, Ergo 60.45, GLM-5.3 Flash 59.42. Coding: Inkling 2 Small 69.8, DeepSeek 1214 67.3, Mistral 5 Flash 66.3, Ergo 65.6, DeepSeek 1017 64.1, GLM-5.3 Flash 63.4, Mistral 5 Nano 61.5, GLM-5.4 60.4, Muse Glimmer 1.5 55.6, MiniMax-M3.1 Flash 53.7, Kimi K3.1 Pro 51, MiMo-V2.6 Pro 42. Long jobs on its own: Mistral 5 Flash 46.3, DeepSeek 1214 45.8, Ergo 43.9, GLM-5.4 41.3, Mistral 5 Nano 39.5, DeepSeek 1017 38.8, Kimi K3.1 Pro 38.7, Muse Glimmer 1.5 37, MiMo-V2.6 Pro 36.4, Inkling 2 Small 28.8, MiniMax-M3.1 Flash 25.7, GLM-5.3 Flash 20.7. Research: Inkling 2 Small 88.5, GLM-5.4 86, MiMo-V2.6 Pro 84.8, DeepSeek 1214 82.4, Kimi K3.1 Pro 82.1, Ergo 81.7, Muse Glimmer 1.5 81.3, DeepSeek 1017 78.6, MiniMax-M3.1 Flash 76.7, Mistral 5 Flash 76.5, GLM-5.3 Flash 73.9, Mistral 5 Nano 68.4. Using a web browser: MiniMax-M3.1 Flash 80.6, MiMo-V2.6 Pro 77.3, Kimi K3.1 Pro 75.9, DeepSeek 1214 70.8, Mistral 5 Flash 69.6, DeepSeek 1017 67.2, GLM-5.4 64.5, GLM-5.3 Flash 59.8, Mistral 5 Nano 58, Muse Glimmer 1.5 48.4, Inkling 2 Small 37.1, Ergo 0. Very hard maths: Mistral 5 Flash 82.11, Kimi K3.1 Pro 78.25, Mistral 5 Nano 77.54, Muse Glimmer 1.5 74.74, DeepSeek 1017 71.23, Ergo 69.82, GLM-5.4 67.37, GLM-5.3 Flash 55.79. Facts from memory: Kimi K3.1 Pro 62.2, DeepSeek 1017 42.5, Ergo 39.3, GLM-5.4 37, Mistral 5 Flash 29.6, Mistral 5 Nano 14.7, Muse Glimmer 1.5 12.5.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-ergo.svg)

Scores: [Epoch AI](https://epoch.ai/data) (downloaded 26 December 2026) and [LiveBench 2.0](https://livebench.ai) (16 December 2026), both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We drew the chart. None of these tests is about writing stories or essays.

**Arena's agent score.** This one comes from people's real tasks, not a fixed test.

![Scores of the original models, not our file. Amazon Ergo: 13th of 14 here at agent work, but sixth at agent coding. Agent work, overall: Kimi K3.1 Pro 1155.93, DeepSeek 1214 1153.82, Mistral 5 Flash 1151.55, GLM-5.4 1131.96, MiMo-V2.6 Pro 1107.96, Hy4.1 Flash 1106, DeepSeek 1017 1102.81, Inkling 2 Small 1102.73, GLM-5.3 1101.7, Kimi K3 1099.6, MiMo-V2.6 Flash 1091.6, Qwen4 35B-A3B 1090.17, Ergo 1085.55, Mistral 5 Nano 1084.8. Agent coding: DeepSeek 1214 1187.83, Kimi K3.1 Pro 1186.76, Mistral 5 Flash 1182.3, GLM-5.4 1149.17, Hy4.1 Flash 1147, Ergo 1133.95, GLM-5.3 1123.72, DeepSeek 1017 1123.22, Inkling 2 Small 1118.68, Mistral 5 Nano 1113.69, MiMo-V2.6 Pro 1112.79, MiMo-V2.6 Flash 1111.53, Kimi K3 1105.28, Qwen4 35B-A3B 1100.07. Agent office work: Kimi K3.1 Pro 1159.98, DeepSeek 1214 1159.78, Mistral 5 Flash 1156.81, GLM-5.4 1142.62, Hy4.1 Flash 1124, Ergo 1108.86, DeepSeek 1017 1108.68, MiMo-V2.6 Pro 1107.76, Inkling 2 Small 1104.8, GLM-5.3 1104.33, Qwen4 35B-A3B 1104.16, Kimi K3 1101.73, MiMo-V2.6 Flash 1099.29, Mistral 5 Nano 1091.28.](https://mousewurx-wicktrim-paper.static.hf.space/graphs/standings-arena-ergo.svg)

Scores: [Arena](https://arena.ai), Agent Arena board of 23 December 2026. They come from its data file ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), except Hy4.1 Flash, read from its page on arena.ai. We drew this chart too.

<details>
<summary><b>Amazon's own scores, and HumanjavaEnterprises' for the quant we started from</b></summary>

Amazon measured the full-size original:

| test | Ergo |
|---|---|
| DeepSWE | 74.2 |
| FrontierSWE v2 | 31.5 |
| Terminal-Bench 4.0 | 46.2 |

HumanjavaEnterprises measured the quant we started from, **before we took any experts out**, with reasoning off:

| test | their IQ2_XXS file |
|---|---|
| GSM8K, 250 questions | 241 right |
| MMLU, 500 questions | 413 right |

Sources: [Amazon's page](https://huggingface.co/Amazon-FMR/Ergo) and [HumanjavaEnterprises' page](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF#evals).

</details>

<details>
<summary><h2 id="how-do-i-run-it" style="display:inline">How do I run it?</h2></summary>

You need llama.cpp with Ergo support, or [Lamplight](https://github.com/MouseWurX/lamplight), our build of it. This is the command as we tested it, with reasoning off:

    llama-server -m WordSmith-Ergo-564B-A55B-154.7GB-IQ2_XXS.gguf --jinja -c 32768 --temp 0.7 --top-p 0.9 --top-k 0 --min-p 0 --chat-template-kwargs '{"enable_thinking":false}'

The engine works out how much fits on your graphics cards and puts the rest in ordinary memory. If it doesn't all fit in the two together, it reads the rest from the drive, which is very slow. We've only tried this file on Lamplight. The quant it comes from was made for ordinary llama.cpp (`ee467158` or newer), so it should run there too, but we haven't tested that. With this command it loaded on Lamplight 59, on a rented computer with 1 RTX PRO 6000 Blackwell Server Edition card. **With Amazon's settings this pick wrote gibberish too often, so use temperature 0.7 and top_p 0.9 instead.** We tested it that way.

**Amazon's settings for the whole model (not for this file)**

Temperature 1.0, top-p 0.99. Reasoning is on by default. Turn it off with `--chat-template-kwargs '{"enable_thinking":false}'`.

</details>

<details>
<summary><h2 id="can-it-see-pictures" style="display:inline">Can it see pictures?</h2></summary>

No. This is a text-only model.

</details>

<details>
<summary><h2 id="how-does-it-do-in-tests" style="display:inline">How does it do in tests?</h2></summary>

Only a quick test so far: four easy questions, two short chats of four turns, and six pieces of writing: a scene, a dialogue, a sonnet, an essay, a talk about a book and a rewrite. One try each, reasoning off, with the settings named above the table. "Whole Ergo" is HumanjavaEnterprises' file with every expert. We haven't run Amazon's full-size original.

This file was asked at temperature 0.7 and top_p 0.9, the whole Ergo at Amazon's settings.

| test | whole Ergo, same quant | this file |
|---|---|---|
| Easy questions, right | 4 of 4 | 3 of 4 |
| Pieces of writing, no fault found by our program | 6 of 6 | 5 of 6 |
| Short chats, no fault found by our program | 1 of 2 | 2 of 2 |

**This is enough to catch a broken file, not to rank it.** With so few questions, a gap of a few can be luck. A program marks the answers. For writing and chats it only looks for faults it can count, such as an empty or cut-off reply, repeating, a missed word limit or a missing name. It can't tell good writing from dull writing.

We also read its replies, and [what we found](#what-we-found) is near the top of this page. This was one reader (Claude), who knew which file wrote them, on a few dozen short replies.

</details>

<details>
<summary><h2 id="how-fast-is-it" style="display:inline">How fast is it?</h2></summary>

[The speed near the top](#what-we-found) is an average over three short replies, one chat at a time, on the rented computer described under [How do I run it?](#how-do-i-run-it). Home computers: not measured yet, and most have less memory than this file needs.

Test it on yours if you like, and [share your numbers](#can-you-tell-us-how-it-went).

</details>

<details>
<summary><h2 id="what-is-not-checked-yet" style="display:inline">What is not checked yet?</h2></summary>

- A full test. The [quick test](#how-does-it-do-in-tests) is small and was one try.
- Reasoning on. The test ran with it off.
- Whether it gets stuck repeating itself in long answers.
- Tools, long agent work and very long chats.
- Speed and memory on home computers, and any engine but Lamplight.
- Its KL divergence from the whole model.
- Other people's cut files of Ergo beside this one.

Maths, science, coding, tools and languages other than English weren't picked for. Expect them to be clearly weaker than in the whole model. Half of the experts are gone, so check any facts it gives you.

</details>

<details>
<summary><h2 id="can-i-check-this-or-make-my-own" style="display:inline">Can I check this, or make my own?</h2></summary>

Yes. [`keep-experts.json`](https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/blob/main/keep-experts.json) lists the 128 experts we kept in each layer, numbered from 0 as in the original. The first layer has no experts, so its line is empty. Every other part of the file is the same as in HumanjavaEnterprises'.

The test questions and the answers to them stay private, so no model can learn them.

</details>

<details>
<summary><h2 id="how-does-it-work" style="display:inline">How does it work?</h2></summary>

A model like this is a big team of small experts. For each word, a router in every layer picks the few that suit it. Most of the file is experts, so taking some out makes it much smaller.

- **Count:** run texts through the whole model and note which experts it picks and how much each one adds.
- **Choose:** in each layer, keep the 128 that carry the most.
- **Cut:** copy those experts, and the matching rows of the router, out of HumanjavaEnterprises' file. Nothing is squeezed or rounded again.
- **Compare:** check every part we kept against the original, byte for byte. We only uploaded the file because they all matched.

We didn't retrain or heal the model after the cut.

</details>

<details>
<summary><h2 id="which-papers-is-this-built-on" style="display:inline">Which papers is this built on?</h2></summary>

- **REAP the Experts: Why Pruning Prevails for One-Shot MoE compression** (Mike Lasby and others, 2025; [arXiv 2510.13999](https://arxiv.org/abs/2510.13999)). Our way of picking is REAP-style: the same measurement, but [added up instead of averaged](#which-experts-did-we-keep-and-why).

</details>

<!-- feedback -->

## Can you tell us how it went?

**Please do.** Good, bad or broken, tell us how these files run for you. The most useful things to say are your graphics card and memory, the app, the speed, and what it got right or wrong.

- **Comment here:** [start a discussion on this page](https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/discussions/new), or [read what others said](https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/discussions). You need a free Hugging Face account.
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
<summary><h2 id="checksums" style="display:inline">Checksum</h2></summary>

| file | bytes | sha256 |
|---|---|---|
| WordSmith-Ergo-564B-A55B-154.7GB-IQ2_XXS.gguf | 154,723,981,184 | `6ad4ea4342bed4589c0c59049b8f3fe2055836ef3d8757254088f07fae72ac8d` |

</details>

## Licence and credit

- Amazon Ergo is Amazon's, under the [Amazon Ergo Open-Weights License](https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/blob/main/LICENSE.md). **It comes with an acceptable use policy (Exhibit A) that applies to this file too, so please read it.** What we changed is in [NOTICE](https://huggingface.co/MouseWurX/WordSmith-Ergo-564B-A55B/blob/main/NOTICE). "Ergo" names only the model this comes from.
- Like any language model, it can be wrong or say things that don't fit. Check answers before you rely on them, above all for health, law or money. Amazon says Ergo is not meant for people under 18.
- The quant is by [HumanjavaEnterprises](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF), from [their open recipe](https://github.com/HumanjavaEnterprises/ergo-upstream).
- Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
