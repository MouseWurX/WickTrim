---
license: apache-2.0
license_link: https://huggingface.co/MouseWurX/Franken-Inkling-2-Mini-26B-GGUF/blob/main/LICENSE
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags: [gguf, franken, joined, mixed-precision, inkling, inkling2, moe, reasoning, llama.cpp]
---

<div style="display:flex;justify-content:space-between;align-items:center">
<a href="https://github.com/MouseWurX/lamplight" style="display:inline-block"><img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lamplight-tile.svg" width="56" alt="Lamplight logo">&nbsp; <b>Lamplight</b></a>
<a href="https://github.com/MouseWurX/Lightsmith" style="display:inline-block"><b>Lightsmith</b> &nbsp;<img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="56" alt="Lightsmith logo"></a>
</div>

---

<p>
<a href="https://huggingface.co/MouseWurX"><img src="https://img.shields.io/badge/Hugging_Face-MouseWurX-1f7a44?logo=huggingface&logoColor=white" alt="MouseWurX on Hugging Face"></a>
<a href="https://huggingface.co/MouseWurX/Franken-Inkling-2-Mini-26B-GGUF/tree/main/make"><img src="https://img.shields.io/badge/Make_it_yourself-joiner_and_plan-1f7a44" alt="The joining program and plan"></a>
<a href="https://huggingface.co/spaces/MouseWurX/Franken-paper"><img src="https://img.shields.io/badge/Paper-Franken--Quanta-1f7a44" alt="Read the paper: Franken-Quanta: Functioning Models from pieces of different donors"></a>
<a href="#how-do-i-run-it" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-text-only.svg" alt="Text Only"></a>
<a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-moe.svg" alt="Mixture of Experts"></a>
<a href="https://huggingface.co/MouseWurX/Franken-Inkling-2-Mini-26B-GGUF/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-666666" alt="License"></a>
</p>

# Franken Inkling 2 Mini 26B GGUF

### Or Frank-inkling, if you like: built from parts somebody already squeezed

This is [Thinking Machines' Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), put together from pieces of finished files that other makers had already published. We tested which parts can be squeezed hard, picked a size for each, fetched just those pieces, and joined them. We squeezed nothing ourselves. Joining the file took under two minutes on a cloud computer. The tests took 51 minutes on four processor cores, and neither cost anything.

**The squeezing is other people's work.** Every part is an unchanged copy, and only the choice of which part goes where is ours. 6.9 GB comes from [Xylolabs'](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) IQ3_XXS file, and 3.4 GB of expert parts from [Unsloth's](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) smaller Q2_K_XL file.

Thinking Machines made the original model. This is not an official release by them or by any of the makers named here, and none of them endorses it.

## Which file should I download?

There is one, **10.3GB-IQ3_XXS**. It's meant for a computer where the next size up doesn't fit.

**If you have room for 11.7 GB, take [Xylolabs' own IQ3_XXS](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) instead.** It's 13% bigger and has 48% less error.

The type in the name is the nearest standard one. Inside, each part has its own size.

| file | GB | Wikipedia | code | medicine | science | math | tool calls | error, all six |
|---|---|---|---|---|---|---|---|---|
| [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) Q2_K_XL | 9.79 | 85% | 95% | 90% | 88% | 90% | 84% | 0.074 |
| **Ours, 10.3GB-IQ3_XXS** | 10.29 | 88% | 95% | 92% | 91% | 91% | 89% | 0.042 |
| [bartowski](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF) IQ2_XXS | 10.32 | 86% | 93% | 89% | 87% | 89% | 88% | 0.072 |
| [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) IQ3_XXS | 10.61 | 88% | 94% | 93% | 91% | 92% | 88% | 0.050 |
| [Xylolabs](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) IQ3_XXS | 11.66 | 93% | 97% | 95% | 95% | 94% | 93% | 0.021 |

The percentages show how often a file picks the same next word as the full model, so higher is better. The last column is the error against the full model (KL divergence), so lower is better. The test text is short, six pieces of about 80 to 100 counted words for each kind, so gaps of a point or two mean little.

- **Against bartowski's IQ2_XXS**, about the same size, ours has 43% less error.
- **Against ISTA-DASLab's Q2_K_XL**, half a gigabyte smaller, ours has 43% less error.
- **Against ISTA-DASLab's IQ3_XXS**, 0.3 GB bigger, ours has 18% less error. The next-word percentages of those two are about level.
- **Against Xylolabs' IQ3_XXS**, 1.4 GB bigger, ours has about twice the error.

## How do I run it?

We tested with [Lamplight](https://github.com/MouseWurX/lamplight/releases) 59, our build of llama.cpp:

    llama-server -m Franken-Inkling-2-Mini-26B-10.3GB-IQ3_XXS.gguf --jinja -ngl 99 -c 16384 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0

Temperature 1.0 is Thinking Machines' own setting for the original, and the rest switches off llama.cpp's extra filters. The command needs a graphics card with room for the whole file. It didn't open on our laptop's 6 GB card, so we asked the questions below on the processor alone, with `--device none` in place of `-ngl 99`. That's slow.

Ordinary llama.cpp should open it too, but that is unproven in our lab, as we have yet to test. Use release b12611 or later: Xylolabs' page says earlier ones skip a scale that some of these parts need, and then the answers come out wrong.

To set how long it thinks, add `--chat-template-kwargs '{"reasoning_effort": "low"}'`. The choices are none, minimal, low, medium, high, xhigh and max.

It reads text only as it stands. The original can see pictures; for that you'd need a picture reader (mmproj) from [Xylolabs](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) or another maker, which we haven't tried with this file.

## Does it still work?

We asked it 44 things on a laptop's processor, always taking the likeliest word:

| file | short questions right | tool calls right | long answers that got stuck |
|---|---|---|---|
| **10.3GB-IQ3_XXS** | 12 of 12 | 22 of 24 | 0 of 8 |

Each tool call had four tools to pick from, and had to name the right one with the right values. We haven't asked the full model the same things.

## What is not checked yet?

Real tasks, long chats, pictures, speed on home graphics cards, and ordinary llama.cpp.

## Can I make one myself?

Yes. The `make` folder has the joining program, the plans, and a list of where every part came from with its SHA-256. With Python 3 and nothing else installed:

    python splice.py 10.3GB-IQ3_XXS.plan.json "Xylolabs/Inkling-2-Mini-GGUF@d6e520e9b1f79865c112ae66223535c9b40ded8a::Inkling-2-Mini-IQ3_XXS.gguf" out.gguf

It fetches 10.3 GB, and you should get exactly this file, SHA-256 `e2ad75682387e3e00d1295af937649fc8ad5e9dabf300576b21c89db54b86d55`.

**This is our second try.** The first two plans, one from Xylolabs' files only and one from five makers, had 22% and 32% more error than this one at the same size. They picked every part from scratch. This one starts from Xylolabs' good file and swaps only as much as it must. The first plans are in `make` too, with names that start with `first-try`.

**A trap if you mix makers yourself:** they store this model's experts in two ways. Xylolabs and Unsloth keep a small scale in a separate part beside the weight. bartowski, AtomicChat and ISTA-DASLab write it into the weight. The names and shapes match, so a simple joiner would mix the two and make a broken file. The scale has to travel with its weight, and our joiner does that.

## Who did this before?

Joining published files isn't new, and others did it before us. [A llama.cpp discussion](https://github.com/ggml-org/llama.cpp/discussions/29399) spliced two published files of one maker, [regrtghsreg's MixDense](https://huggingface.co/regrtghsreg/Qwen3.6-35B-A3B-MixDense-GGUF) joins parts of two Unsloth files, and [Thireus' GGUF Tool Suite](https://github.com/Thireus/GGUF-Tool-Suite) plans a size for each part and then fetches and joins them. [patrickbdevaney's Kimi file](https://huggingface.co/patrickbdevaney/Kimi-K3.1-Pro-24GB-GPU-GGUF) joins another maker's experts with their own version of the other parts. Our paper has the full list, and how we tested: [Franken-Quanta](https://huggingface.co/spaces/MouseWurX/Franken-paper) (first draft).

## Licence and credit

- **The model:** [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini). All credit for what it knows and does is theirs.
- **The squeezed parts:** [Xylolabs](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) and [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
- **The engine:** [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp).

Licence: [Apache-2.0](https://huggingface.co/MouseWurX/Franken-Inkling-2-Mini-26B-GGUF/blob/main/LICENSE), the same as the model and both makers' pages. Use is also subject to Thinking Machines' [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/). What we changed is in [NOTICE](https://huggingface.co/MouseWurX/Franken-Inkling-2-Mini-26B-GGUF/blob/main/NOTICE).

Something wrong or missing? Tell us in the Community tab.
