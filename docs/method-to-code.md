# From the method to the code

Where each step of [the method](method.md) is written, so you can read it without searching. All scripts are in
[`src/wicktrim/scripts/`](../src/wicktrim/scripts). Each opens with a note on what it reads, what it writes and which function to start with.

In a hurry, read three functions: `drift_one` (what a rounding error costs), `pick` (how the bytes are spent) and `Mat.codes` (how a
finished file is rounded again). Together they are about 170 lines.

## Read: what each weight sees, and what it affects

| In the method | Script | Function |
|---|---|---|
| the text and the words that count | `src/wicktrim/text.py` | `answers` asks the model, `blend` mixes its answers with plain text and notes which letters it wrote |
| the mask: only the model's own words | `wick_mask.py` | `weights` for a chat, `token_weights` for each token |
| the pass over the text | `hess_hf.py` | `main`, and in it `read_text`: one piece forward, labels drawn from the model's own odds, one backward |
| $`H_{in}`$ and $`H_{out}`$ of an ordinary layer | `hess_hf.py` | the hooks `fwd` and `bwd` in `main` |
| the same for each expert of a mixture | `hess_hf.py` | `recording_forward` |
| which GGUF weight belongs to which layer | `hess_hf.py` | `match_names`: by the numbers in them, not by name |
| $`H_{out}`$ of the experts of NemoChonk (its diagonal) | `nemochonk_mjf.py`, `nemochonk.py` | `Sums` adds them up, `load` opens the model |
| $`H_{in}`$ only, on one card | `hess_hf.py` | `by_layer`, used for the rounding of our large files |

This is the Masked Job Fisher (MJF). The labels are drawn from the model's own odds, not taken from the text, which makes $`H_{out}`$ the
curvature of the KL divergence at the full model.

## Price: every weight at every type

| In the method | Script | Function |
|---|---|---|
| $`\frac{n}{2\cdot\mathrm{words}}\,\mathrm{tr}(H_{out}\,\Delta W\,H_{in}\,\Delta W^\top)`$ | `plain_drift.py` | `drift_one` |
| the written weight, read back from the file llama-quantize made | `plain_drift.py` | `tensor` |
| one expert's statistics, and the average for experts that were rarely picked | `expert_stats.py` | `expert_hessians` |
| the output head: the real KL divergence with only the head squeezed | `parts_drift.py` | `head_cost` |
| the word embeddings: from the gradient at each word read | `parts_drift.py` | `emb_cost` |
| weights the importance matrix never saw | `imatrix_gaps.py` | the whole script |

## Check: a few layers for real

| In the method | Script | Function |
|---|---|---|
| which layers to measure, and whether the prices rank them right | `plain_probe.py` | `main` |
| the measurement: the KL divergence of a file | `kld_check.sh`, and `kld` in `src/wicktrim/measure.py` | both run llama.cpp's `llama-perplexity` |
| putting the prices on the measured scale | `plain_correct.py` | `factors` |

## Sweep: the measured price of every part

| In the method | Script | Function |
|---|---|---|
| the whole list of tensors, and what to squeeze together | `part_sweep.py` | `lay_out` |
| squeezing a part inside the loaded model and reading the text | `part_sweep.py` | `cmd_build` builds the C++ program beside it |
| a matrix's price from the two measurements it is in | `part_sweep.py` | `prices`, `settle`, `curve` |
| do the parts add up to real plans | `part_sweep.py` | `foretold`, `judge`, `cmd_check` |
| nothing left out: of the prices, of a plan | `part_sweep.py` | `cmd_require`, `cmd_cover` |

## Plan: the least drift for the exact bytes

| In the method | Script | Function |
|---|---|---|
| reading the prices, setting the budget | `plain_plan.py` | `read_err`, `plan` |
| spending the bytes: hull walk, filling the gap, swaps | `bits_pick.py` | `pick`; `clean_ladder` and `hull` prepare the choices |
| small joining matrices kept at 8 bits | `src/wicktrim/llama.py`, `src/wicktrim/make.py` | `joining` finds them, `settle` makes room for them |
| the same plan, with writing speed counted | `plan_speed.py` | `fit` and `main`; used for one Glimmer file, not by the program |
| weights that were squeezed without a plan | `plan_guard.py`, `squeezed` in `src/wicktrim/llama.py` | `left_out` |

The planner is a good search, not a proof: `pick` never goes over the budget, but its answer may not be the best possible one.

## Gate: stop a plan that would lose, before the rounding

| In the method | Script | Function |
|---|---|---|
| are the prices right between groups of weights; if not, correct them and plan again | `plan_gate.py` | `check_prices`, `fit`, `corrected`, `make_plan` |
| do the prices claim far more than the model shows | `plan_gate.py` | `claim`, `jumps` |
| does the plan beat the best rival's types at the same bytes, on every text | `plan_gate.py` | `cmd_run`, `ahead` |
| does the rounding help on three layers alone, on every text | `plan_gate.py` | `cmd_trial`, `trial_layers` |
| is the judging text really unseen | `plan_gate.py` | `overlap` |
| only the plan that passed may be rounded | `plan_gate.py` | `cmd_require` |

## Round: better codes, same bytes

| In the method | Script | Function |
|---|---|---|
| the whole loop, and when it stops | `iq_round.py` | `improve` |
| choosing codes and signs again, a group of columns at a time | `iq_round.py` | `Mat.codes` |
| choosing the scales again | `iq_round.py` | `Mat.scales`, `Mat.restart` |
| the K types, which also have an offset | `iq_round.py` | `MatK` |
| a type's bytes to codes and back | `iq_round.py` | `unpack`, `pack`, `unpack_k`, `pack_k` |

A move is taken only if it lowers $`\mathrm{tr}(\Delta W\,H_{in}\,\Delta W^\top)`$. The rounding looks at the input side only; $`H_{out}`$ is used
for the prices. The goal is the one GSQ has; the search is ours ([CREDITS.md](../CREDITS.md)).

## Test: against llama.cpp's own files

| In the method | File | Function |
|---|---|---|
| closeness, writing speed, two simple questions | `src/wicktrim/measure.py` | `kld`, `speed`, `sane` |
| better, slower, tie, worse or broken | `src/wicktrim/measure.py` | `compare`, `verdict` |
| KL divergence on the model's own answers only | `wick-kld-answers.sh`, `wick_kld_answers.py` | `answer_mask` |

## All of it, in order

`make` in [`src/wicktrim/make.py`](../src/wicktrim/make.py) is the program: it runs the steps above one after the other. The runs that
made our published files are in [`runs/`](../runs), and [reproduce.md](reproduce.md) says how to repeat them.

## Tune: the channels of a finished file

Not part of the program. One published file has it, Glimmer's WICK-3-RT.

| In the method | Script | Function |
|---|---|---|
| how loud each channel is, in the full model and in ours | `forward_tune.py` | `probe` |
| the gain for each channel, and where it can go for free | `forward_tune.py` | `gains`, `plan_edits` |
| the gains folded into the norms and the blocks' scales | `forward_tune.py` | `apply_edits`, `scale_rows` |
| a round stays only if the drift on other text falls | `forward_tune.py` | `main`, `paired` |

| Also in the scripts folder | For |
|---|---|
| `calib_text.py`, `goal_chats.py`, `ultra_jobs.py` | the text of our large runs |
| `hess_imatrix.py` | an importance matrix from statistics that were already read |
| `quant_many.py`, `gguf_mix.py` | writing several files without doing the same work twice; swapping parts between files |
| `hess_rehearse.py`, `hf_verify.py`, `plain_probe.sh`, `ll_parse_special.sh` | large rented runs: a rehearsal, a download check, the layer check as a shell step, chat markers in our engine's tools |
