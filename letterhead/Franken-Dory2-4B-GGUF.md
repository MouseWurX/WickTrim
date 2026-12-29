---
license: other
license_name: openmdw-1.1
license_link: https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF/blob/main/LICENSE
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language: [en]
tags: [gguf, franken, joined, mixed-precision, nemotron, nemotron-labs, dory2, dory2.0, looped-model, reasoning, llama.cpp]
---

<div style="display:flex;justify-content:space-between;align-items:center">
<a href="https://github.com/MouseWurX/lamplight" style="display:inline-block"><img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lamplight-tile.svg" width="56" alt="Lamplight logo">&nbsp; <b>Lamplight</b></a>
<a href="https://github.com/MouseWurX/Lightsmith" style="display:inline-block"><b>Lightsmith</b> &nbsp;<img style="display:inline-block;margin:0;vertical-align:middle" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/lightsmith-tile.svg" width="56" alt="Lightsmith logo"></a>
</div>

---

<p>
<a href="https://huggingface.co/MouseWurX"><img src="https://img.shields.io/badge/Hugging_Face-MouseWurX-1f7a44?logo=huggingface&logoColor=white" alt="MouseWurX on Hugging Face"></a>
<a href="https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF/tree/main/make"><img src="https://img.shields.io/badge/Make_it_yourself-joiner_and_plans-1f7a44" alt="The joining program and plans"></a>
<a href="https://huggingface.co/spaces/MouseWurX/Franken-paper"><img src="https://img.shields.io/badge/Paper-Franken--Quanta-1f7a44" alt="Read the paper: Franken-Quanta: Functioning Models from pieces of different donors"></a>
<a href="#how-do-i-run-it" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-text-only.svg" alt="Text Only"></a>
<a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-dense.svg" alt="Dense"></a>
<a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16" style="display:inline-block"><img style="margin:0 0 6px" src="https://mousewurx-wicktrim-paper.static.hf.space/logo/tag-looped.svg" alt="Looped"></a>
<a href="https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-OpenMDW--1.1-666666" alt="License"></a>
</p>

# Franken Dory2 4B GGUF

### Built from parts other people already squeezed

This is [NVIDIA's Dory2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), put together from pieces of finished files that other makers had already published. We picked a size for every part of the model, fetched just those pieces, and joined them. We squeezed nothing ourselves. Joining one file took about half a minute on a cloud computer and cost nothing.

**Nearly all of it is Xylolabs' work.** Their eight files supply more than 99% of the bytes in both of ours. Without [their page](https://huggingface.co/Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) this one wouldn't exist.

The goal is to cost less, and to be something you can do at home. It's a proof that the idea works, not the best file you can get. **If you just want the best small Dory2 we have, take [Wicked Dory2.0 4B](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF) instead.** On the same test, these two have 5% and 15% more error than our Wicked files of the same size.

NVIDIA made the original model. This is not an official release by NVIDIA or by any of the makers below, and none of them endorses it.

## Which file should I download?

| file | download | same next word as the full model | same number, Xylolabs' own file of that size |
|---|---|---|---|
| **2.1GB-IQ3_M** | 2.1 GB | 91.4% | 90.7% |
| **2.4GB-IQ4_XS** | 2.4 GB | 94.2% | 94.2% |

Take the 2.4 GB one if it fits. "Same next word" is how often the file's first choice for the next word matches the full-size model's. A different word isn't always a wrong one.

The type in each name, such as IQ3_M, is the nearest standard one. Inside, each part has its own size.

## How much error, and on what?

Error is how far a small file strays from the full-size model when it picks its next word. This is how much more or less error each file has than Xylolabs' own file of the same size. Below zero is better:

| kind of text | 2.1 GB | 2.4 GB |
|---|---|---|
| Wikipedia | -14% | -1% |
| code | -15% | -17% |
| medicine | -8% | -14% |
| science | +2% | -7% |
| math | -4% | -10% |
| tool calls | -2% | -3% |
| **average** | **-7%** | **-9%** |

The text was short, about 5,200 words read by each file, so a difference of a few percent on one kind of text can be chance. On science the 2.1 GB file came out slightly behind.

**Mixing several makers added nothing here.** We also made a mix from Xylolabs' files alone, and it scored the same within the noise. Xylolabs is the strongest maker for this model at nearly every size, so there was little for the others to add. The gain comes from choosing a better size for each part.

**The plan wasn't free.** We chose the sizes with a test of every part that we had already paid for, $23.62 of rented graphics cards, for our Wicked files. A plan made only from free public data did no better than Xylolabs' own files: level at 2.4 GB and 3% behind at 2.1 GB.

## How do I run it?

Dory2.0 is new, and ordinary llama.cpp can't open it yet. We tested with [Lamplight](https://github.com/MouseWurX/lamplight/releases), our build of llama.cpp, which opens it from release 56 on:

    llama-server -m Franken-Dory2-4B-2.4GB-IQ4_XS.gguf --jinja -ngl 99 -c 16384 --override-kv dory2.num_loops=int:2 --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0

This model runs its middle layers one to four times for every word. NVIDIA recommends two, which is what the line above sets. Leave that part out and it runs four. The temperature and top-p are NVIDIA's advice too. For quick answers without the thinking, add `--chat-template-kwargs '{"enable_thinking": false}'`.

It reads text only, no pictures.

## Do they still work?

We asked both files the same 100 things as our Wicked files, at two loops, always taking the likeliest word:

| file | short questions right | tool calls right | long answers that got stuck |
|---|---|---|---|
| the full model, 8.2 GB | 12 of 12 | 46 of 48 | 0 of 40 |
| **2.4GB-IQ4_XS** | 12 of 12 | 45 of 48 | 0 of 40 |
| **2.1GB-IQ3_M** | 12 of 12 | 46 of 48 | 0 of 40 |

Each tool call had four tools to pick from, and had to name the right one with the right values.

## What is not checked yet?

Real tasks, long chats, speed on home graphics cards, and any loop count but two.

## Can I make one myself?

Yes. The `make` folder has the joining program, the plan for each file, and a list of where every part came from with its SHA-256. With Python 3 and nothing else installed:

    python splice.py 2.4GB-IQ4_XS.plan.json "Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF@2f772941::NVIDIA-Nemotron-Labs-Dory2.0-4B-IQ4_XS.gguf" out.gguf

It fetches about 2.5 GB and should give you exactly the file on this page:

| file | sha256 |
|---|---|
| 2.1GB-IQ3_M | `68b930239e3d615a648962049c67f9ba301a82c173996f547d90db0aebe14b66` |
| 2.4GB-IQ4_XS | `81a20bcdb3e7d850eb67a80485177b316ef70acbbd970aa310a767aadaf7edf6` |

For the 2.1 GB file, use its own plan and `-IQ3_M.gguf` at the end of the Xylolabs name.

## Who did this before?

Joining published files isn't new, and others did it before us. [A llama.cpp discussion](https://github.com/ggml-org/llama.cpp/discussions/29399) spliced two published files of one maker, [regrtghsreg's MixDense](https://huggingface.co/regrtghsreg/Qwen3.6-35B-A3B-MixDense-GGUF) joins parts of two Unsloth files, and [Thireus' GGUF Tool Suite](https://github.com/Thireus/GGUF-Tool-Suite) plans a size for each part and then fetches and joins them.

## Licence and credit

- **The model:** [NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). All credit for what it knows and does is theirs.
- **The squeezed parts:** [Xylolabs](https://huggingface.co/Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) (761 of 774 parts in the 2.1 GB file, 755 in the 2.4 GB one), [niruai](https://huggingface.co/niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) (13 and 18) and [HollowRose](https://huggingface.co/HollowRose/Dory2.0-4B-GGUF) (1, in the 2.4 GB file).
- **The engine:** [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp).

Licence: [OpenMDW-1.1](https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF/blob/main/LICENSE), the same as NVIDIA's model and all three makers' pages. What we changed is in [NOTICE](https://huggingface.co/MouseWurX/Franken-Dory2-4B-GGUF/blob/main/NOTICE).

Something wrong or missing? Tell us in the Community tab.
