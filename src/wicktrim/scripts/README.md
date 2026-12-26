# The scripts

The method, one script a step. `wicktrim make` runs the first group in this order. Each one works by itself too: `--help` lists its
options, and the note at its top says what it reads and writes. They need llama.cpp's `gguf-py` (`pip install ./llama.cpp/gguf-py`).
[From the method to the code](../../../docs/method-to-code.md) names the function behind each step.

| Step | Script | In | Out |
|---|---|---|---|
| Read | `hess_hf.py` | the Hugging Face model, a text, optional weights for each stretch of it | one file of statistics for each weight |
| Read | `imatrix_gaps.py` | the full GGUF and its importance matrix | the weights it does not cover |
| Price | `plain_drift.py` | the full GGUF, the statistics, one GGUF per type | `prices.tsv`: weight, type, bytes, drift |
| Price | `parts_drift.py` | the same, for the output head and the word embeddings | more rows of the same |
| Check | `plain_probe.py` | the prices and the measured KLD of a few layers | whether the prices rank layers right |
| Check | `plain_correct.py` | the same | prices on the scale of the measured layers |
| Plan | `plain_plan.py` | prices and a number of bytes | a type list for `llama-quantize --tensor-type-file` |
| Gate | `plan_gate.py` | the plan, the best rival's types, text nothing was planned on | the plan to build, or a stop before the expensive part |
| Round | `iq_round.py` | the full GGUF, the planned GGUF, the statistics | the same file with better codes |

`bits_pick.py` (spending the bytes), `wick_mask.py` (which words count) and `expert_stats.py` (one expert's statistics) are used by these.

Our large runs ([`runs/`](../../../runs/README.md)) use these as well:

| Script | What it does |
|---|---|
| `fast_convert.py` | llama.cpp's own converter, with several processes writing the file; the result is the same, byte for byte |
| `kld_check.sh` | the KL divergence of any GGUF files from the full model |
| `wick-kld-answers.sh`, `wick_kld_answers.py` | the same, on the model's own answers only |
| `hess_imatrix.py` | an importance matrix for llama.cpp from statistics already read, without reading the text again |
| `forward_tune.py` | adjusts how loud the channels of a finished file are, with forward passes only; same bytes and speed |
| `plan_speed.py` | a plan that counts writing speed |
| `plan_guard.py` | names the weights that were squeezed without a plan |
| `quant_many.py`, `gguf_mix.py` | writes several files without doing the same work twice; swaps parts between files |
| `rival_gguf.py` | reads a finished GGUF a matrix at a time, from disk or a link, without fetching the whole file |
| `write_gguf.py` | writes a GGUF from finished matrices, one at a time, without ever making the full-size file. Same bytes as llama-quantize: checked on a 0.6 GB stand-in of Hy4.1 flash with four types (llama.cpp d5805a31), identical once `--file-type` names the type it was asked for |
| `goal_chats.py`, `ultra_jobs.py`, `calib_text.py` | has the model answer jobs, and turns the chats into a text with its own words marked |
| `plain_probe.sh` | the layer check as a step for a shell script |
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
have yet to test. Our files of this model are on its [page](https://huggingface.co/MouseWurX/NemoChonk-Nano-95B-A7B-Preview-WickTrim-GGUF).
