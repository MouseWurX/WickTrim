<div align="center">

<img src="docs/logo/wicktrim-icon.svg" width="72" alt="">

# WickTrim

### Trimming the wick lets it burn brighter with less

[![Paper](https://img.shields.io/badge/Paper-technical_report-c2700c)](https://huggingface.co/spaces/MouseWurX/WickTrim-paper)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-MouseWurX-c2700c?logo=huggingface&logoColor=white)](https://huggingface.co/MouseWurX)
[![Video](https://img.shields.io/badge/Video-explained-c2700c?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=_x4YjVZVz5Q)
[![Tests](https://github.com/MouseWurX/WickTrim/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MouseWurX/WickTrim/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/License-GPL--3.0-666666)](LICENSE)

</div>

WickTrim makes a language model small enough to run at home. You pick the model and the file size. Shrinking a model always makes its answers a little
different from the original's. On our tests, at most sizes we've tried, WickTrim keeps them closer to the original than llama.cpp's standard way of shrinking does. The result
is a plain GGUF file that runs in any app built on llama.cpp that supports the model and the file's types.

> **Tried it? Please tell us how it went.** We're desperate for feedback, good or bad. [Here's how to reach us and how to help](#can-i-help).

## How much closer?

**Error** is how far the small model strays from the full one when it picks its next word. Lower is better, and 0 would be a perfect copy.

The graphs show every maker whose files we've scored, including the sizes where theirs beat ours.

### Qwen 4 35B

![Qwen 4 35B: error on Wikipedia text, lower is better. WickTrim: 12 GB 0.181, 13 GB 0.139, 14 GB 0.107, 15 GB 0.085, 17 GB 0.057, 19 GB 0.046, 21 GB 0.034, 25 GB 0.029; Xylolabs GSQ: 12 GB 0.178, 13 GB 0.140, 14 GB 0.105, 15 GB 0.085; ISTA DASLab: 12 GB 0.206, 13 GB 0.154, 14 GB 0.117, 15 GB 0.094, 17 GB 0.070, 19 GB 0.044; Unsloth: 11 GB 0.189, 12 GB 0.157, 13 GB 0.126, 14 GB 0.104, 16 GB 0.071, 17 GB 0.060, 19 GB 0.048, 23 GB 0.034; Xylolabs other: 15 GB 0.105, 16 GB 0.089, 17 GB 0.071, 18 GB 0.059, 19 GB 0.050, 20 GB 0.045, 23 GB 0.032, 26 GB 0.025; llama.cpp: 12 GB 0.374, 13 GB 0.365, 14 GB 0.235, 15 GB 0.169, 17 GB 0.148, 19 GB 0.087, 21 GB 0.075, 25 GB 0.041.](docs/graphs/qwen4-wiki.svg)

![Qwen 4 35B: error on code, lower is better. WickTrim: 12 GB 0.201, 13 GB 0.169, 14 GB 0.131, 15 GB 0.105, 17 GB 0.068, 19 GB 0.053, 21 GB 0.038, 25 GB 0.030; Xylolabs GSQ: 12 GB 0.184, 13 GB 0.147, 14 GB 0.117, 15 GB 0.094; ISTA DASLab: 12 GB 0.210, 13 GB 0.165, 14 GB 0.128, 15 GB 0.107, 17 GB 0.083, 19 GB 0.051; Unsloth: 11 GB 0.159, 12 GB 0.138, 13 GB 0.119, 14 GB 0.100, 16 GB 0.065, 17 GB 0.061, 19 GB 0.048, 23 GB 0.035; Xylolabs other: 15 GB 0.115, 16 GB 0.104, 17 GB 0.068, 18 GB 0.066, 19 GB 0.053, 20 GB 0.050, 23 GB 0.035, 26 GB 0.026; llama.cpp: 12 GB 0.325, 13 GB 0.333, 14 GB 0.235, 15 GB 0.166, 17 GB 0.151, 19 GB 0.088, 21 GB 0.078, 25 GB 0.046.](docs/graphs/qwen4-code.svg)

- **On Wikipedia text**, no file we've scored beats ours at the same size or smaller.
- **On code**, that's only true from 19 GB up. Below that, Unsloth's files are better: ours have 5% to 26% more error than ones about 0.8 GB smaller.
- **At 12 and 13 GB**, Unsloth's files beat ours on both texts if you have 0.2 to 0.3 GB more room.
- **Beside Xylolabs' GSQ-RCO files**, ours are level on Wikipedia text and have 10% to 15% more error on code. Theirs fill about 0.6 GB more, which probably accounts for most of that.
- **Beside llama.cpp's own recipe**, a few small parts take more space in ours. We gave llama.cpp's files the same fix, so the graph shows what the rest is worth.
- **"Xylolabs other"** are their regular files: their own mix of llama.cpp's types. They don't say how they round.
- **The numbers differ a little from our model page's table.** Here every file but llama.cpp's uses the same 8-bit word table. llama.cpp's use their own smaller one, which adds about 0.003 at most.

### Glimmer 1.5 30B

![Glimmer 1.5 30B: error on Wikipedia text, lower is better. WickTrim: 10 GB 0.108, 11 GB 0.079, 13 GB 0.034, 14.5 GB 0.024, 16 GB 0.011, 18.5 GB 0.005; Xylolabs GSQ: 10 GB 0.118, 11 GB 0.085, 12 GB 0.056, 13 GB 0.031; ISTA DASLab: 8 GB 0.301, 9 GB 0.234, 10 GB 0.169, 11 GB 0.107; Unsloth: 10 GB 0.121, 11 GB 0.085, 12 GB 0.078, 13 GB 0.036, 14.5 GB 0.024, 18.5 GB 0.007; Xylolabs other: 11 GB 0.105, 12 GB 0.060, 13 GB 0.038, 14.5 GB 0.020, 16 GB 0.013, 18.5 GB 0.006; llama.cpp: own recipe not scored on this text yet.](docs/graphs/glimmer-wiki.svg)

![Glimmer 1.5 30B: error on C code, lower is better. WickTrim: 10 GB 0.084, 11 GB 0.062, 13 GB 0.026, 14.5 GB 0.031, 16 GB 0.015, 18.5 GB 0.006; Xylolabs GSQ: 10 GB 0.117, 11 GB 0.093, 12 GB 0.066, 13 GB 0.035; ISTA DASLab: 8 GB 0.246, 9 GB 0.212, 10 GB 0.163, 11 GB 0.111; Unsloth: 10 GB 0.109, 11 GB 0.077, 12 GB 0.075, 13 GB 0.036, 14.5 GB 0.024, 18.5 GB 0.008; Xylolabs other: 11 GB 0.158, 12 GB 0.090, 13 GB 0.060, 14.5 GB 0.034, 16 GB 0.021, 18.5 GB 0.010; llama.cpp: own recipe not scored on this text yet.](docs/graphs/glimmer-c.svg)

![Glimmer 1.5 30B: error on other code, lower is better. WickTrim: 10 GB 0.091, 11 GB 0.066, 13 GB 0.032, 14.5 GB 0.034, 16 GB 0.017, 18.5 GB 0.006; Xylolabs GSQ: 10 GB 0.130, 11 GB 0.101, 12 GB 0.067, 13 GB 0.038; ISTA DASLab: 8 GB 0.280, 9 GB 0.228, 10 GB 0.189, 11 GB 0.128; Unsloth: 10 GB 0.115, 11 GB 0.082, 12 GB 0.081, 13 GB 0.039, 14.5 GB 0.025, 18.5 GB 0.008; Xylolabs other: 11 GB 0.164, 12 GB 0.098, 13 GB 0.065, 14.5 GB 0.035, 16 GB 0.021, 18.5 GB 0.010; llama.cpp: own recipe not scored on this text yet.](docs/graphs/glimmer-other.svg)

- **The text is fresh**: no plan or rounding of ours has read it. It's also harder than the Qwen 4 text, so don't compare across models.
- **10 GB, our 10.7 GB download:** ours is the closest we've scored. It has 11% less error than Unsloth's on Wikipedia text, 22% less on C code and 21% less on other code. Against Xylolabs' GSQ-RCO file it has 8%, 28% and 30% less.
- **11 GB, our 11.5 GB download:** ours is the closest, and most of the lead is on code. It has 19% less error than Unsloth's on C code and 20% less on other code. On Wikipedia text the two are about level. Against Xylolabs' GSQ-RCO file it has 7%, 33% and 35% less.
- **12 GB:** we don't have a file here. Xylolabs' GSQ-RCO one is much closer than our 11.5 GB file for plain English. On code the two are about level, and ours is 0.9 GB smaller.
- **13 GB, our 14.1 GB download:** ours for code, Xylolabs' GSQ-RCO file for plain English. Ours has 11% more error on Wikipedia text, 25% less on C code and 17% less on other code.
- **14.5 GB:** no clear win. Xylolabs' regular file beats ours on Wikipedia text, 0.020 against 0.024. Ours has 10% less error on C code. With 0.5 GB more room, Unsloth's file is the better pick, and for code
  our own 13 GB one is closer too.
- **16 GB and up:** ours are the closest we've scored. They're also a little bigger, by 0.2 GB at 16 and 0.6 GB at 18.5.
- **Our three smallest are new.** We picked them by their scores on this text, so small leads may be partly luck. For the 10.7 and 11.5 GB ones we also chose the last scaling step that way, from three choices. Those two were replaced on 24 December under the same names, so [check your copy](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF) if you have an older one.

### Cascade 3 30B

![Cascade 3 30B: error on Wikipedia text, lower is better. WickTrim: 14 GB 0.125, 15 GB 0.113, 16 GB 0.098, 17 GB 0.078, 18 GB 0.053, 19 GB 0.037, 23 GB 0.032; llama.cpp: 14 GB 0.572, 18 GB 0.075, 19 GB 0.040, 23 GB 0.032; Xylolabs: 17 GB 0.105, 18 GB 0.081, 19 GB 0.040; netprojects: 14 GB 0.254, 16 GB 0.158; FiskQ: 17 GB 0.099; mradermacher: 18 GB 0.118; ISTA DASLab: no files for this model; Unsloth: no files for this model.](docs/graphs/cascade-wiki.svg)

![Cascade 3 30B: error on code, lower is better. WickTrim: 14 GB 0.054, 15 GB 0.048, 16 GB 0.042, 17 GB 0.032, 18 GB 0.024, 19 GB 0.015, 23 GB 0.012; llama.cpp: 14 GB 0.246, 18 GB 0.028, 19 GB 0.016, 23 GB 0.013; Xylolabs: 17 GB 0.045, 18 GB 0.035, 19 GB 0.017; netprojects: 14 GB 0.089, 16 GB 0.055; FiskQ: 17 GB 0.054; mradermacher: 18 GB 0.054; ISTA DASLab: no files for this model; Unsloth: no files for this model.](docs/graphs/cascade-code.svg)

- **ISTA DASLab and Unsloth** have no files of this model that we could find. Xylolabs' are regular ones here, not labelled GSQ-RCO.
- **At 14.3 GB**, llama.cpp has no standard file. We made two plain mixes of its types and compared with the better one.
- **From 15.2 to 17 GB**, llama.cpp has no standard file either. These three are for cards that can't fit the 18 GB file. If it fits, take it: on
  Wikipedia text even llama.cpp's own 18 GB file is about level with our 17 GB one.
- **At 22.6 GB**, ours and llama.cpp's are about the same on Wikipedia text. On code, ours has 9% less error.

### NemoChonk 95B

![NemoChonk 95B: error on Wikipedia text, lower is better. WickTrim: 27 GB 0.128, 30 GB 0.114, 34 GB 0.071, 40 GB 0.032, 46 GB 0.019; Xylolabs GSQ: 28 GB 0.133, 32 GB 0.087, 38 GB 0.056, 41 GB 0.037, 44 GB 0.023, 50 GB 0.008; Unsloth: 27 GB 0.263, 38 GB 0.059, 41 GB 0.051, 50 GB 0.009; Xylolabs other: 28 GB 0.615, 40 GB 0.096; llama.cpp: own recipe not scored on this text yet; ISTA DASLab: no files for this model.](docs/graphs/nemochonk-wiki.svg)

![NemoChonk 95B: error on C code, lower is better. WickTrim: 27 GB 0.215, 30 GB 0.200, 34 GB 0.144, 40 GB 0.076, 46 GB 0.048; Xylolabs GSQ: 28 GB 0.838, 32 GB 0.725, 38 GB 0.517, 41 GB 0.079, 44 GB 0.054, 50 GB 0.015; Unsloth: 27 GB 0.336, 38 GB 0.104, 41 GB 0.089, 50 GB 0.015; Xylolabs other: 28 GB 0.711, 40 GB 0.196; llama.cpp: own recipe not scored on this text yet; ISTA DASLab: no files for this model.](docs/graphs/nemochonk-c.svg)

![NemoChonk 95B: error on other code, lower is better. WickTrim: 27 GB 0.171, 30 GB 0.160, 34 GB 0.108, 40 GB 0.057, 46 GB 0.035; Xylolabs GSQ: 28 GB 0.526, 32 GB 0.406, 38 GB 0.294, 41 GB 0.060, 44 GB 0.042, 50 GB 0.012; Unsloth: 27 GB 0.246, 38 GB 0.073, 41 GB 0.061, 50 GB 0.010; Xylolabs other: 28 GB 0.604, 40 GB 0.145; llama.cpp: own recipe not scored on this text yet; ISTA DASLab: no files for this model.](docs/graphs/nemochonk-other.svg)

- **This is the same fresh text** as for Glimmer. ISTA DASLab have no file of this model that we could find.
- **Up to 41 GB**, ours are the closest for their size. Xylolabs' 32 and 37 GB files do well on Wikipedia text too, but on code they have 3 to 5 times the error of our 34 GB one.
- **44 to 46 GB:** close to a tie. Ours has 12% to 20% less error than Xylolabs' 44 GB file, and is 1.7 GB bigger.
- **50 GB:** take someone else's. We have no file that big, and Xylolabs' and Unsloth's have about half the error of our biggest one on Wikipedia text and about a third on code.

<details>
<summary><b>Unsloth's own numbers for Qwen 4 and Glimmer</b></summary>

Unsloth also publish their own error numbers, for [Qwen 4](https://unsloth.ai/docs/models/qwen4) and
[Glimmer](https://unsloth.ai/docs/models/muse-glimmer). They used different text, an average over 11 and 10 kinds that includes other languages and very long documents. So a number
here can't be held against one of ours to say who is closer.

![Qwen 4 35B: Unsloth's own error numbers, on their test. UD-IQ1_S, 9.8 GB: 0.3008; UD-IQ1_M, 10.8 GB: 0.2458; UD-IQ2_XXS, 11.9 GB: 0.1935; UD-IQ2_XS, 13 GB: 0.1616; UD-IQ2_S, 14 GB: 0.1312; UD-IQ2_M, 15.1 GB: 0.1084; UD-Q2_K_XL, 16.2 GB: 0.0928; UD-IQ3_XXS, 17.2 GB: 0.076; UD-IQ3_S, 18.3 GB: 0.0664; UD-Q3_K_XL, 19.4 GB: 0.0569; UD-IQ4_XS, 20.5 GB: 0.0532; UD-IQ4_NL, 21.6 GB: 0.0474; UD-Q4_K_S, 22.7 GB: 0.0429; UD-Q4_K_M, 23.7 GB: 0.0387; UD-Q4_K_XL, 24.7 GB: 0.0375; UD-Q5_K_S, 25.9 GB: 0.0319; UD-Q5_K_M, 27 GB: 0.0292; UD-Q5_K_XL, 27.8 GB: 0.0278; UD-Q6_K, 29.2 GB: 0.0259; UD-Q6_K_XL, 30.5 GB: 0.0247; UD-Q8_K_XL, 40.5 GB: 0.0171.](docs/graphs/qwen4-unsloth.svg)

![Glimmer 1.5 30B: Unsloth's own error numbers, on their test. UD-IQ2_XXS, 10.74 GB: 0.1085; UD-IQ2_XS, 11.51 GB: 0.0835; UD-IQ2_M, 12.25 GB: 0.0749; UD-Q2_K_XL, 12.44 GB: 0.0711; UD-IQ3_XXS, 13.12 GB: 0.0566; UD-IQ3_M, 13.35 GB: 0.0545; UD-Q3_K_XL, 14.12 GB: 0.0454; UD-IQ4_XS, 15.68 GB: 0.0312; UD-Q5_K_M, 19.19 GB: 0.0142; UD-Q5_K_L, 19.77 GB: 0.0129; UD-Q5_K_XL, 21.78 GB: 0.0105; UD-Q6_K_XL, 26.25 GB: 0.0066; Q8_0, 29.61 GB: 0.0054.](docs/graphs/glimmer-unsloth.svg)

</details>

These are our best files. [All the results](docs/results.md) has every number, with the files that lost, broke or came out too slow.

## Where can I download the models?

| model | our files | which one to pick |
|---|---|---|
| **[Qwen 4 35B-A3B](https://huggingface.co/MouseWurX/Wicked-Qwen4-35B-A3B-GGUF)** | 24, 25, 26, 27, 29, 31, 34 and 37 GB | the biggest one that fits. 11.5 GB of each can sit in ordinary memory. For coding on a card with less than about 20 GB, try [Unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) first |
| **[Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Wicked-Muse-Glimmer-1.5-30B-GGUF)** | 10.7, 11.5, 14.1, 15.3, 16.9 and 19.8 GB | 16.9 or 19.8 GB if one fits. By size, 10.7 GB suits a 12 GB card and 14.1 GB a 16 GB one, but we haven't run them on those yet. Around 12.4 and 15.3 GB [Xylolabs'](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) or [Unsloth's](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) can suit you better: see [the graphs](#glimmer-15-30b) |
| **[Cascade 3 30B-A3B](https://huggingface.co/MouseWurX/Wicked-Cascade3-30B-A3B-GGUF)** | 14.3, 15.2, 16.0, 17.0, 18.0, 18.9 and 22.6 GB | 14.3 GB for a 16 GB card, 18.9 GB if you have the room |
| **[Mistral 5 Nano "NemoChonk" 95B-A7B Preview](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF)** | 27.3, 29.8, 34.0, 40.0 and 45.9 GB | the biggest one that fits your card and ordinary memory together. Go to 40 GB if you can: it has about half the error of 34 GB. With room for 50 GB, take [Unsloth's](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) or [Xylolabs'](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) |

## Can I make my own?

Yes, with one line, on a Linux machine of your own or one that you rent by the minute. On Windows, paste it inside WSL. For anything but small models it needs an NVIDIA card.

```bash
curl -fsSL https://raw.githubusercontent.com/MouseWurX/WickTrim/main/start.sh | bash -s -- Qwen/Qwen3-0.6B
```

It looks at the model first and stops there if it can't work or if the machine is too small. Then it sets up what is missing, tests every part, makes the file and says where it is. The same line again goes on where a stopped run was. It keeps the version of WickTrim that the run began with; `--update` takes the newest, which may test parts again.
With `--look` after the model's name it only looks, which is free.

### Which machine do I rent?

You rent on your own account. We never see your account or your keys. The first look says how much memory and disk the model needs.

| Where | How |
|---|---|
| Hugging Face Jobs | from any computer with the `hf` program: `hf jobs run --flavor t4-small --timeout 12h --secrets HF_TOKEN pytorch/pytorch:2.14.1-cuda12.6-cudnn9-devel bash -c "curl -fsSL https://raw.githubusercontent.com/MouseWurX/WickTrim/main/start.sh \| bash -s -- Qwen/Qwen3-0.6B --save yourname/my-model"`. It ends by itself. It keeps nothing, so `--save` is needed, and a job that hits its time limit starts from zero |
| RunPod | a PyTorch pod with a network volume of 50 GB or more (it sits at `/workspace`). Paste the line in its terminal. The pod's own volume disk works too, but you may not get at it for a while after the pod is switched off, if somebody else has rented its card. Without any volume it stops at once, because your file would be lost |
| Vast.ai | a `pytorch/pytorch` image ending in `-devel`. Paste the line in its terminal or as the on-start script |

When it is done, the script switches a RunPod or Vast.ai machine off, also after a run that failed. It leaves it on only if a finished file would be lost, and says so. If a file is finished and `--save` was not used, it waits 15 minutes first and says how to fetch the file; otherwise 2. `--stay-on` leaves it running. A RunPod pod that can't be stopped because it has a network volume is deleted instead; everything is on the volume, and any other pod can open it. A machine that is switched off, and a network volume, still cost a little for the disk: delete them once you have your file. If a run ended without a file, the reason is at the end of its log, next to the folder it worked in.

It looks for up to three files of about the same size from other makers on Hugging Face, and yours has to beat them. `--beat` names your own choice.

`--max-hours 5` sets a limit. Once the first real tests are timed, the run says how long the rest of them will take, and stops there if it is over the limit. Add `--price 0.40`, what the machine costs an hour, to see it in dollars. `--save yourname/my-model` copies the
finished file to a private Hugging Face page of yours; it needs your token in `HF_TOKEN`.

> [!IMPORTANT]
> This start script is new. It has made one real model on a rented RunPod pod with an RTX 4090: Qwen3 0.6B at 368 MB, with 52% less drift than llama.cpp's own planner's file and 66% less than Unsloth's ([study 55](docs/studies.md#55-from-one-pasted-line-on-a-rented-card)).
> The whole run takes about 3 hours, about $2.75 at $0.89 an hour. That is an estimate: ours was done in two parts, after a fault that is fixed now. Bigger models, Vast.ai and Hugging Face Jobs are unproven in our lab, as we have yet to test.

### Setting it up by hand

You need Python 3.10 or newer and a C++ compiler with CMake.

```bash
# 1. WickTrim
git clone https://github.com/MouseWurX/WickTrim
pip install ./WickTrim

# 2. llama.cpp (leave out -DGGML_CUDA=ON without an NVIDIA card)
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build llama.cpp/build -j --config Release
pip install ./llama.cpp/gguf-py

# 3. See whether anything is missing
wicktrim check --llama llama.cpp

# 4. Make a file. Every part of the model is tested alone at every size first, so a small model takes many hours without a card
wicktrim make Qwen/Qwen3-0.6B --size 3 --out my-model --llama llama.cpp
```

`my-model` then holds the WickTrim file, llama.cpp's file of the same size, and a report that says which one is closer. A run that stops goes on
where it was when you start it again.

> [!NOTE]
> This is an early release. The program has made whole files of small models only so far. We made the big files above with
> [our own run scripts](runs/README.md), and planned them from calculated prices. Not every file had every step: see [how it works](#how-does-it-work). Since 24 December 2026 every part is tested instead, and only Qwen3 0.6B has been made from start to finish that way.

### What if the file would lose?

Then WickTrim tells you before the slow part. Once it has a plan, it tests it on seven kinds of text that it hasn't planned on (Wikipedia, code, medicine, science, math, tool calls and long chats), against
llama.cpp's own best file of the same size, the finished file itself. A model that can see is also asked about pictures. If the plan is not closer on all of them, it stops, says by how much, and tells you what to use instead. To beat another maker's
file, name it with `--beat FILE.gguf` in place of `--size`: yours then gets the same size and has to win against the finished file. You can name several, if they are the same size. Without it, only llama.cpp's own files are
tested against, and the report says so. There is no option to round it all the same.

### Is there an app?

![The app while it makes a file](docs/window.png)

Yes, it runs the same steps in a window. Do steps 1 and 2 above, install [Rust](https://rustup.rs), and start it with:

```bash
cargo run --release --manifest-path WickTrim/gui/Cargo.toml --bin wicktrim-app
```

If it can't find `wicktrim`, set the `WICKTRIM` variable to the command's full path.

<details>
<summary><b>Fit it to your own work</b></summary>

Give it a file with your own prompts. The model's answers to them then count as much as each public text when every part is tested, and the rounding is fitted to them too:

```bash
wicktrim make Qwen/Qwen3-0.6B --size 3 --out my-model --prompts my-prompts.txt --llama llama.cpp
```

`my-prompts.txt` holds one prompt a line (or `.jsonl` with `prompt` or `messages`). The model answers them on your computer. One prompt in ten is held back
as a test. A few hundred is a good number; [examples/prompts.txt](examples/prompts.txt) shows the form. This has been tested up to the measuring step, not
through a finished file.

</details>

<details>
<summary><b>All the commands, and what a run needs</b></summary>

| Command | What it does |
|---|---|
| `wicktrim check` | says what this computer is missing, and how big a model fits |
| `wicktrim make MODEL --size SIZE --out FOLDER` | makes the file and its report. `MODEL` is a Hugging Face name or a folder with the original weights |
| `wicktrim make MODEL --beat FILE.gguf --out FOLDER` | the same, at the size of another maker's file, which yours has to beat |
| `wicktrim make MODEL --beat find --out FOLDER` | looks for up to three files to beat on Hugging Face, near `--size`, one from each maker |
| `wicktrim make MODEL --beat FILE.gguf --beat-eye MMPROJ.gguf --out FOLDER` | the same for a model that can see. The size is that of both files, and you get two: the model and its `mmproj` picture reader |
| `wicktrim look MODEL` | says what a run would need, from the first bytes of the model's files. Free |
| `wicktrim compare FULL.gguf A.gguf B.gguf` | measures how close any GGUF files are to the full model |

`--size` takes bits (`2`, `3`, `4`, `5`, `6`), a file size (`14GB`) or a llama.cpp type (`IQ3_XXS`). Without a size you get 4 bits, or about 14 GB if 4 bits would not fit a 16 GB card. With a file size, WickTrim matches the biggest llama.cpp
recipe that stays under it. Give the same command again to carry on a stopped run.
Without a connection, `--text FOLDER` reads the test texts from a folder: `wiki-train.txt`, `wiki-valid.txt`, `wiki-test.txt`, the same three for `code`, `medicine`, `science` and `math`, and `tools-train.json`, `long-train.json` and so on. A model that can see also needs 24 photos there. A run with a connection leaves everything in `work/text`.

| A run needs | |
|---|---|
| Memory | graphics memory of about 1.25 times the model's size on disk, over all cards together. Without a card: main memory of 2.5 times, and patience. The tests keep over 1 GB of odds a text in main memory; when there is no room for all seven, they are read in rounds. Scoring a finished file on long chats takes up to about 5 GB more |
| Disk | about 9 times the model's size, and 30 GB for the programs and the tests |
| Model | the original weights, not a GGUF. Both llama.cpp and `transformers` have to support the model |
| System | full runs on Linux only so far. The tests also pass on Windows and Mac. On Windows, make files inside WSL: testing the parts needs g++ |

</details>

## Is it as good as GSQ-RCO?

About as good. We beat it at some sizes and lose at others. GSQ-RCO is the strongest rival we know of, and two groups publish files made with it:
ISTA DASLab, who made the method, and Xylolabs. Here is our 3-bit Qwen 4 file beside theirs:

| model | file | graphics memory it fills | error, Wikipedia | error, code |
|---|---|---|---|---|
| Qwen 4 35B | Xylolabs Q2_K_XL | 13.6 GB | 0.140 | 0.147 |
| | **ours** | 14.0 GB | 0.110 | 0.134 |
| | ISTA DASLab IQ3_XXS | 14.0 GB | 0.117 | 0.128 |
| | Xylolabs IQ3_XXS | 14.6 GB | **0.105** | **0.117** |

We scored two more models on newer text that no file of ours was planned or rounded with. It is harder, so compare within this table only:

| model | file | download | error, Wikipedia | error, C code | error, other code |
|---|---|---|---|---|---|
| Glimmer 1.5 30B | Xylolabs IQ2_XS | 11.5 GB | 0.085 | 0.093 | 0.101 |
| | **ours** | 11.5 GB | **0.079** | **0.062** | **0.066** |
| | ISTA DASLab IQ3_S | 13.4 GB | 0.107 | 0.111 | 0.128 |
| Glimmer 1.5 30B | Xylolabs Q3_K_XL | 14.1 GB | **0.031** | 0.035 | 0.038 |
| | **ours** | 14.1 GB | 0.034 | **0.026** | **0.032** |
| NemoChonk 95B, 2 bits | **ours** | 27.3 GB | **0.128** | **0.215** | **0.171** |
| | Xylolabs IQ2_XXS | 28.2 GB | 0.133 | 0.838 | 0.526 |
| NemoChonk 95B, 3 bits | **ours** | 40.0 GB | **0.032** | **0.076** | **0.057** |
| | Xylolabs IQ3_XXS | 41.4 GB | 0.037 | 0.079 | 0.060 |

On Glimmer ours is ahead at 11.5 GB, by a little on Wikipedia text and more on code. At 14.1 GB Xylolabs' file is better for plain English and ours for code, and at 12.4 GB they have a file and we don't. On NemoChonk ours are better, and smaller. At 50 GB they have a file and we don't, and it's far
closer than our biggest. We did use this text to choose
between versions of our 27.3 GB file and the Glimmer ones, so their small leads on Wikipedia could be partly luck.

ISTA DASLab have also tested theirs on real tasks, and we haven't yet. The code of their [GSQ](https://github.com/IST-DASLab/GSQ) and
[RCO](https://github.com/IST-DASLab/RCO) is public too. [Every file we scored](docs/results.md#against-gsq-rco) is in the results.

## Can I check this?

Yes. Everything our published files were made with is here:

- **[Repeat it](docs/reproduce.md)**: run the method on a small model, look up the types in every published file, and see what we got when we made one of them twice (65 minutes on one 80 GB card, $2.27, the same scores).
- **[Read it](docs/method-to-code.md)**: each step of the method, and the function that does it.
- **[See the runs](runs/README.md)**: the script, versions and raw scores behind each published file.
- **[See all 52 studies](docs/studies.md)**: what worked, what tied and what failed.

One part can't be repeated. Some of the text behind our estimate of which parts matter is private, so you can use those numbers but not calculate them again.
[Here is what that means](docs/reproduce.md#what-you-cant-repeat-and-why).

## How does it work?

Some parts of a model matter more than others. The program squeezes every part alone, at every size, and reads how far the model drifts. Parts that matter more get more space, taken from the parts that matter less.
The finished plan has to beat other files of its size before the numbers are rounded better. Nothing is cut out and nothing is retrained.

```mermaid
flowchart LR
    A[Test<br/>every part alone<br/>at every size] --> B[Check<br/>do the parts add up<br/>in whole models?]
    B --> C[Plan<br/>least drift for<br/>the exact size]
    C --> D[Compare<br/>with other files of that size<br/>on new text]
    D --> E[Round<br/>better numbers,<br/>same size]
    E --> F[Test<br/>the finished file]
```

That is how the program works since 24 December 2026. Our published files were made before that: most of their prices were calculated and corrected on a few measured layers ([what was done for them](docs/reproduce.md)). The first whole model made the new way is Qwen3 0.6B
([study 49](docs/studies.md#49-the-program-start-to-finish-on-a-whole-small-model),
and on seven kinds of text in [study 54](docs/studies.md#54-the-program-on-all-seven-kinds-of-text)).

For those files WickTrim estimates which parts matter: a calculation. Really squeezing a part and scoring the model is the way to check it, and how much of that we did differs by model:

| model | how we checked the estimate |
|---|---|
| Qwen 4 | not at all. We calculated it on the Uncensored version of the model, and never squeezed parts one at a time |
| Glimmer | 6 of the 52 layers for the three biggest files, and 12 groups of parts as well for the three smallest |
| Cascade | each of the 23 expert layers alone, for the 14.3 to 17 GB files. From 18 GB up there is no plan: every expert is stored the same way, so the gain is from the rounding |
| NemoChonk | 8 of the 28 expert layers. The 40 GB file has no plan either |

We did score every finished file. No file you can download comes from a run that tested every part. On small models we have compared the ways of planning since: on one, real tests beat plans from a simple calculation
([study 50](docs/studies.md#50-prices-from-real-tests-or-from-a-calculation)), and on the other the tested plan lost to a plain file ([study 51](docs/studies.md#51-planned-expert-types-against-one-type-for-all)).

[How WickTrim works](docs/method.md) has the maths, and the [paper](https://huggingface.co/spaces/MouseWurX/WickTrim-paper) has the rest.

## What can't it do yet?

- **We don't know if closer means better at real tasks.** We measured how close the files are, not how many jobs they get right.
- **None of our files had every part tested for real.** What that would gain on a large model is unproven in our lab, as we have yet to test.
- **It doesn't win every time.** Some of our files tied, lost or broke. The report tells you when llama.cpp's file is the better one.
- **The program hasn't made a full-size model yet.** That is unproven in our lab, as we have yet to test. The biggest so far is Qwen3 0.6B.
- **Speed on home graphics cards** is unproven in our lab, as we have yet to test. On rented cards, most of our files write as fast as llama.cpp's, and the slowest one 8% slower.
- **Nobody outside has repeated a result yet**, as far as we know. You could be the first.

[All the limits](docs/limits.md)

## Can I help?

Yes, please. **We're desperate for feedback**, and we can only be as good as the community behind us. You don't need to write code: a result from your own computer, won or lost, is the most useful thing you can send.

- **Tell us how it went:** [open an issue](https://github.com/MouseWurX/WickTrim/issues/new), or start a discussion on the Hugging Face page of the model you used ([all our models](https://huggingface.co/MouseWurX)). Say which file, card and app you used.
- **Reach me directly:** I'm MouseWurX on both [GitHub](https://github.com/MouseWurX) and [Hugging Face](https://huggingface.co/MouseWurX). Tag @MouseWurX in any issue or discussion.
- **Send a change:** [CONTRIBUTING.md](CONTRIBUTING.md) has the steps. Ideas and clearer wording count too.
- **Find your way around, with or without an AI model:** [method to code](docs/method-to-code.md) names the function behind each step, and the table at the bottom of this page says what each folder holds.

## What else do you make?

<table>
<tr><td width="80" height="64"><img src="docs/logo/lightsmith-tile.svg" width="48" height="48" alt="Lightsmith logo"></td><td><a href="https://github.com/MouseWurX/Lightsmith"><b>Lightsmith</b></a>, our local AI assistant.</td></tr>
<tr><td width="80" height="64"><img src="docs/logo/lamplight-tile.svg" width="48" height="48" alt="Lamplight logo"></td><td><a href="https://github.com/MouseWurX/lamplight"><b>Lamplight</b></a>, the engine Lightsmith runs models on, built from llama.cpp.</td></tr>
<tr><td width="80" height="64"><img src="docs/logo/bob-tile.svg" width="48" height="48" alt="Bob logo"></td><td><a href="https://github.com/MouseWurX/Bob"><b>Bob</b></a>, the assistant that came before Lightsmith. WickTrim started here.</td></tr>
</table>

---

<details>
<summary><b>What is in this repository</b></summary>

| Path | What it is |
|---|---|
| [`src/wicktrim/`](src/wicktrim) | the command: the steps, the measuring and the report |
| [`src/wicktrim/scripts/`](src/wicktrim/scripts/README.md) | the method, one script a step. Each can be read, changed and run by itself |
| [`gui/`](gui) | the desktop app |
| [`runs/`](runs/README.md) | the scripts, prices, type lists and raw scores of our published files |
| [`docs/`](docs) | [results](docs/results.md), [studies](docs/studies.md), [method](docs/method.md), [method to code](docs/method-to-code.md), [how to check us](docs/reproduce.md), [limits](docs/limits.md) and [news](docs/news.md) |
| [`docs/results.json`](docs/results.json), [`tools/figure.py`](tools/figure.py) | the graphs' numbers, and the script that draws them |
| [`tools/gguf_types.py`](tools/gguf_types.py) | lists the types in any GGUF |
| [`tests/`](tests) | `python -m pytest` |

</details>

<details>
<summary><b>How we measured the error</b></summary>

It is the mean KL divergence (KLD) from the full BF16 model, over 32 pieces of 2,048 tokens. For Qwen 4 and Cascade the Wikipedia text is WikiText-2's test part, and the code is
llama.cpp's own C and C++. Every llama.cpp file there was made from the same weights with an importance matrix.
The other Qwen 4 files share one 8-bit word table in the graphs.

For Glimmer and NemoChonk we used fresh text. The Wikipedia pages are from April 2026, the C code is from zstd, libuv and LevelDB, and the other code is Python, Rust and TypeScript from Flask, ripgrep and Vue. We haven't scored llama.cpp's own recipe on it yet. "Xylolabs other" are their regular files
([Glimmer](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-GGUF), [NemoChonk](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF)). NemoChonk's error is measured from Mistral's own MXFP4 release. Glimmer's sizes in the graphs are the download without the token table,
which can stay in ordinary memory.

In the first GSQ-RCO table, the Qwen 4 files also have a big word table.
We scored theirs with an 8-bit one and ours with its own 4-bit one.

</details>

<details>
<summary><b>Cite this</b></summary>

```bibtex
@techreport{wicktrim2026,
  title  = {WickTrim: Cuts and Bits from One Byte Budget},
  author = {{MouseWurX}},
  year   = {2026},
  url    = {https://huggingface.co/spaces/MouseWurX/WickTrim-paper}
}
```

</details>

**Want to help?** Results help most: open an issue with the `report.json` of your run, whether it won or lost. For code, see [CONTRIBUTING.md](CONTRIBUTING.md).

**Thank you** to [llama.cpp](https://github.com/ggml-org/llama.cpp), which defines the format and writes every file, and to the people behind
[YAQA](https://arxiv.org/abs/2505.22988), [RCO](https://arxiv.org/abs/2605.00649), [GSQ](https://arxiv.org/abs/2604.18556) and
[NariQ](https://arxiv.org/abs/2611.26157), whose ideas this builds on. [CREDITS.md](CREDITS.md) says what came from where, and who published the idea of one budget for cuts and bits before us.

**Licence:** GPL-3.0-or-later. The app in `gui/` is GPL-3.0-only, because [Lightsmith](https://github.com/MouseWurX/Lightsmith) is, whose look it uses. A model
file you make stays under the licence of the model it came from.
