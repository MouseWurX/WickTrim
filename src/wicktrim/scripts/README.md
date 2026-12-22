# The scripts

`wicktrim make` runs these in order. Each one works by itself too; `--help` lists its options, and the notes at the top
say what it reads and writes. They need llama.cpp's `gguf-py` on `PYTHONPATH`.

| Step | Script | In | Out |
|---|---|---|---|
| Read | `trellis/hess_hf.py` | the Hugging Face model, a text, optional weights for each stretch of it | one file of statistics per weight |
| Read | `imatrix_gaps.py` | the full GGUF and its importance matrix | the weights it does not cover |
| Price | `trellis/plain_drift.py` | the full GGUF, the statistics, one GGUF per type | `prices.tsv`: weight, type, bytes, drift |
| Check | `trellis/plain_probe.py` | `prices.tsv` and the measured KLD of a few layers | whether the prices rank layers right |
| Check | `trellis/plain_correct.py` | the same | prices on the scale of the measured layers |
| Plan | `trellis/plain_plan.py` | prices and a number of bytes | a type list for `llama-quantize --tensor-type-file` |
| Round | `trellis/iq_round.py` | the full GGUF, the planned GGUF, the statistics | the same file with better codes |

`bits_pick.py` (the byte budget), `trellis/wick_mask.py` (which words count) and `trellis/trl_run.py` (one function: each
expert's statistics) are used by the others.

These files are also what our Forge runs, so some comments are dated work notes, and some options are for its kits.
"Brain" in them means the model.
