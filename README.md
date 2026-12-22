# WickTrim

WickTrim squeezes a language model to an exact file size and spends the bytes where they matter most to the model's
answers. The result is a plain GGUF: it runs in llama.cpp and the apps built on it, with nothing extra to install.

You give it a model from Hugging Face and a size. You get back the file, llama.cpp's own file of the same size, and a
report that says which of the two is closer to the full model.

**This is early.** Read [What has and hasn't been proven](#what-has-and-hasnt-been-proven) before you trust a file.

## Use it

You need Python 3.10 or newer, a C++ compiler with CMake, and for anything but small models an NVIDIA card.

```bash
# 1. WickTrim
git clone https://github.com/MouseWurX/WickTrim
pip install ./WickTrim

# 2. llama.cpp (leave out -DGGML_CUDA=ON without an NVIDIA card)
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build llama.cpp/build -j --config Release
pip install ./llama.cpp/gguf-py

# 3. see whether anything is missing
wicktrim check --llama llama.cpp

# 4. try it: a small model, little text, no card needed (about an hour on a 4-core computer)
wicktrim make Qwen/Qwen3-0.6B --size 3 --out my-model --quick --llama llama.cpp
```

`--size` takes bits (`2`, `3`, `4`, `5`, `6`), a file size (`14GB`) or a llama.cpp type (`IQ3_XXS`). With a file size,
WickTrim matches the biggest llama.cpp recipe that stays under it.

A stopped run goes on where it was when you give the same command again. Leave out `--quick` for a file you want to keep.

### Fit it to your own work

```bash
wicktrim make Qwen/Qwen3-0.6B --size 3 --out my-model --prompts my-prompts.txt --llama llama.cpp
```

`my-prompts.txt` holds one prompt a line (or `.jsonl` with `prompt` or `messages`). The model answers them on your
computer, and the bytes go where those answers need them. One prompt in ten is held back and used as a test. A few
hundred prompts is a good number; `examples/prompts.txt` shows the form.

### What a run needs

| | |
|---|---|
| Memory | graphics memory of about 1.25 times the model's size on disk, over all cards together. Without a card: main memory of 2.5 times, and patience |
| Disk | about 5 times the model's size, and up to 20 GB for the tests |
| Model | the original weights from Hugging Face, not a GGUF. Both llama.cpp and `transformers` have to support the model |
| System | tested on Linux only. Windows and Mac are unproven in our lab, as we have yet to test |

### The report

| Result | Meaning |
|---|---|
| better | closer to the full model than every file of its size that was tested, by more than the error of the test |
| slower | the same, but it writes more than 3% slower than another file |
| tie | no clear difference: use the stock file |
| worse | another file of that size is closer: use that one |
| broken | it fails a simple question the full model answers |

If your llama.cpp has its own planner (`llama-quantize --target-size`), its file is made and tested too, so a WickTrim
file has to beat both.

`wicktrim compare full.gguf a.gguf b.gguf` runs the same closeness test on any files you have.

### The window

The same program with a window, written in Rust. It looks like [Lightsmith](https://github.com/MouseWurX/Lightsmith) and
runs the `wicktrim` program you installed above, so do steps 1 and 2 first.

![The window while a file is made](docs/window.png)

```bash
cargo run --release --manifest-path WickTrim/gui/Cargo.toml --bin wicktrim-app
```

You need [Rust](https://rustup.rs). If the window can't find `wicktrim`, set the `WICKTRIM` variable to its full path. The
window has been opened and used on Linux only.

## How it works

1. **Read.** The model reads text, or its own answers to your prompts. For every weight we record what goes in, and how
   much each output matters to the model's next words.
2. **Price.** llama.cpp writes every weight at every type (2 to 8 bits). From the two records we work out how far each
   version would move the model's next words, a number called drift.
3. **Check the prices.** Six single layers are squeezed for real and measured. If the price list ranked them wrongly, it
   is put on the scale of the real numbers.
4. **Plan.** One type for each weight, with the least total drift for exactly the bytes of llama.cpp's file.
5. **Write.** llama.cpp writes the file.
6. **Round better.** The codes inside the file are searched again, with the same types and bytes, so that each layer's
   output changes less. This is kept only if it measures better.
7. **Test.** Closeness on text none of the steps read, writing speed, and two simple questions.

It never cuts experts out of a mixture-of-experts model.

Each step is a script you can read, change and run by itself: see [the scripts](src/wicktrim/scripts/README.md). The full
method is in the [technical report](https://huggingface.co/spaces/MouseWurX/WickTrim-paper).

## What has and hasn't been proven

Closeness is KLD on wikitext-2 against the full model, lower is closer. Each file has the bytes of the llama.cpp file it
is compared with. These runs used the same scripts, driven by our own rental kits and not by this program.

| Model | Size | WickTrim | llama.cpp | |
|---|---|---|---|---|
| Qwen 4 35B-A3B Uncensored | IQ3_XXS | 0.162 | 0.268 | better, same speed |
| Qwen 4 35B-A3B Uncensored | IQ4_XS | 0.066 | 0.096 | better, but writes at 92% to 99% of the speed, depending on the card |
| Muse Glimmer 1.5 30B | IQ3_XXS | 0.345 | 0.105 | **worse**: the price list ranked layers wrongly. Step 3 was added because of this |
| Muse Glimmer 1.5 30B | IQ4_XS | 0.125 | 0.022 | **worse**, same reason |
| Nemotron-Labs Cascade 3 30B | 16.6 GB | 0.074 | 0.074 | tie |
| Nemotron-Labs Cascade 3 30B | 9.6 GB of experts | 1.07 | 1.57 | **broken**: it could not answer a simple question |

So one full-size model has come out better so far, and two have not. Also not proven:

- that a closer file does more jobs right. We have only measured closeness;
- this program on a full-size model or on a graphics card. It has made one file from start to finish, below;
- against llama.cpp's own planner on a full-size model;
- against the GSQ-RCO files of ISTA-DASLab at the same size.

The one file this program has made so far, Qwen3 0.6B as a quick run on a processor:

| At 0.35 GB | KLD | Same next word | "The capital of France is" |
|---|---|---|---|
| WickTrim | 0.357 | 70% | wrong |
| llama.cpp's own planner | 0.463 | 66% | right |
| llama.cpp IQ3_XXS | 0.770 | 58% | wrong |

It is the closest of the three, and still **broken**: the full model says Paris and this file doesn't. Closeness alone is
not enough, which is why each run also asks simple questions.

If you run it, an issue with your `report.json` helps, whatever the result.

## Licence and credits

GPL-3.0-or-later, see [LICENSE](LICENSE); the window in `gui/` is GPL-3.0-only, because Lightsmith is. WickTrim stands on other people's work: see [CREDITS.md](CREDITS.md). A file you
make stays under the licence of the model it came from.
