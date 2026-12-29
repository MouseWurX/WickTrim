# The scripts

The method, one script a step. `wicktrim make` runs the first group in this order. Each one works by itself too: `--help` lists its
options, and the note at its top says what it reads and writes. They need llama.cpp's `gguf-py` (`pip install ./llama.cpp/gguf-py`).
[From the method to the code](../../../docs/method-to-code.md) names the function behind each step.

| Step | Script | In | Out |
|---|---|---|---|
| Read | `hess_hf.py` | the Hugging Face model, a text, optional weights for each stretch of it | one file of statistics for each weight |
| Read | `imatrix_gaps.py` | the full GGUF and its importance matrix | the weights it does not cover |
| Words | `words.py` | the model's tokenizer, the texts | the texts cut in pieces, inside the model's own chat turn |
| Sweep | `part_sweep.py`, `part_read.py`, `part_sweep.cpp` | the full GGUF (or, with `--squeezed-start`, a finished Q5, Q6 or Q8 one), its importance matrix, the cut texts | the measured cost of every part alone at every size, a count of what is tested, and prices; or a stop |
| All | `cores.py` | nothing | how many cores and how much memory are ours, on a machine that is rented in part |
| Several cards | `side_by_side.py` | the list of tests, or the rounding, and the command for one card | the same scores and the same file, from all cards at once. Also over several computers, and a table of time and cost beforehand |
| Plan | `plain_plan.py` | the complete sweep and a number of bytes | a type list for `llama-quantize --tensor-type-file` |
| Gate | `plan_gate.py` | the sweep, the plan, the rivals' finished files, text nothing was planned on | leave to round, or a stop before the expensive part |
| Win or lose | `keep_rule.py` | two files' drift on each text | the one rule: it wins clearly overall and is not worse on any text. The gate and the report ask it |
| Round | `iq_round.py` | the gate's folder, the full GGUF, the planned GGUF, the statistics | the same file with better codes |

`bits_pick.py` (spending the bytes) and `wick_mask.py` (which words count) are used by these.

`part_sweep.py build` makes the test program, on Linux with `g++`. On Windows it takes CMake and Visual Studio's build tools, and `--bin` is the folder of a finished llama.cpp of the same version, with its `.dll` files. Every change to it is built and tried on tiny models on a Windows machine at GitHub.

No script here plans from prices that were not measured part by part, and none rounds a plan that has not beaten the rivals' finished files. There is no option for it.

Our large runs ([`runs/`](../../../runs/README.md)) use these as well:

| Script | What it does |
|---|---|
| `fast_convert.py` | llama.cpp's own converter, with several processes writing the file; the result is the same, byte for byte |
| `kld_check.sh` | the KL divergence of any GGUF files from the full model |
| `wick-kld-answers.sh`, `wick_kld_answers.py` | the same, on the model's own answers only |
| `hess_imatrix.py` | an importance matrix for llama.cpp from statistics already read, without reading the text again |
| `gguf_mix.py` | swaps parts between files |
| `rival_gguf.py` | reads a finished GGUF a matrix at a time, from disk or a link, without fetching the whole file |
| `write_gguf.py` | writes a GGUF from finished matrices, one at a time, without ever making the full-size file. Same bytes as llama-quantize: checked on a 0.6 GB stand-in of Hy4.1 flash with four types (llama.cpp d5805a31), identical once `--file-type` names the type it was asked for |
| `goal_chats.py`, `ultra_jobs.py`, `calib_text.py` | has the model answer jobs, and turns the chats into a text with its own words marked |
| `hess_rehearse.py`, `hf_verify.py` | before a paid run: will it fit and how long will it take; is the download whole |
| `ll_parse_special.sh` | makes our engine's measuring tools read chat markers |

## Dory2.0 (NVIDIA)

`dory2.py` loads NVIDIA's [Dory2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) into PyTorch, because Transformers has no class for it yet; `hess_hf.py` picks it up by itself. The model
runs its 24 middle layers up to four times for each word, and every loop is counted. `WICKTRIM_LOOPS=2` measures at two loops. On the
real weights its odds match our engine's on a processor (a KL divergence of 0.0006 at two loops and 0.0005 at four, 254 words of C code). It has
not run on a graphics card: unproven in our lab, as we have yet to test.

## NemoChonk (Mistral 5 Nano)

It has no class in a released Transformers, so `hess_hf.py` can't open it by itself. These fill the gap. They are not part of `wicktrim make`.

| Script | What it does |
|---|---|
| `nemochonk.py` | loads Mistral's own files into PyTorch, with the experts kept at their 4 bits |
| `nemochonk_mjf.py` | the output side of the measuring step, for all its expert weights in one read of the text |
| `nemochonk_tiny.py` | writes a made-up model of a few MB in the same layout, for the tests |

On the real weights, the class was compared with our engine on 8 pieces of text: a KL divergence of 0.0019 between the two. The
measuring step read 192 pieces of 2048 words in 616 seconds on one H200, with 98.9 GB in use at the peak. Other cards are unproven in our lab, as we
have yet to test. Our files of this model are on its [page](https://huggingface.co/MouseWurX/Wicked-NemoChonk-95B-A7B-Mistral-5-Nano-GGUF).
