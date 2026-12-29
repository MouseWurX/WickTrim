# From the method to the code

Where each step of [the method](method.md) is written, so you can read it without searching. All scripts are in
[`src/wicktrim/scripts/`](../src/wicktrim/scripts). Each opens with a note on what it reads, what it writes and which function to start with.

In a hurry, read three functions: `lay_out` (every part and size that has to be tested), `pick` (how the bytes are spent) and `Mat.codes` (how a
finished file is rounded again). Together they are about 150 lines.

## Read: what each weight sees, and what it affects

| In the method | Script | Function |
|---|---|---|
| the pictures and their questions | `src/wicktrim/pictures.py` | `every` |
| the model's answers to them | `words.py` | `ask_about` writes the prompts; the C++ program beside it answers them |
| can the model see, and what is in its picture reader | `part_sweep.py` | `sees`, `eye_of`, `all_tensors` |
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

## Sweep: the measured price of every part at every size

| In the method | Script | Function |
|---|---|---|
| the model's own list of parts, and every size each one fits | `part_sweep.py` | `lay_out` |
| squeezing one part inside the loaded model and reading the text | `part_sweep.py` | `cmd_build` builds the C++ program beside it |
| cutting the texts, and the chat turn | `words.py` | `turn`, `written`, `cut` |
| starting a test at the layer it changes | `part_read.py` | `Reader`, `Matrix`, `match` |
| the count: what is tested, what is missing | `part_sweep.py` | `counted`, `cmd_count`, `complete` |
| a part's price: its own score, nothing else | `part_sweep.py` | `prices`, `table_of` |
| do the parts add up to real whole layouts | `part_sweep.py` | `foretold`, `judge`, `cmd_check` |
| under 3 bits: the plan's whole model against the files to beat | `part_sweep.py` | `rivals_cost`, `cmd_choose` |
| two halves of the layers, priced apart | `part_sweep.py` | `level`, `righted`, `front` |
| the plan as a whole model against its forecast | `part_sweep.py` | `cmd_choose` |
| do the two readers agree | `part_sweep.py` | `cmd_agree` |
| nothing left out: of the tests, of a plan | `part_sweep.py` | `checked`, `cover` |
| weights the importance matrix never saw | `imatrix_gaps.py` | the whole script |
| the KL divergence of a finished file | `kld_check.sh`, and `kld` in `src/wicktrim/measure.py` | both run llama.cpp's `llama-perplexity` |

## Plan: the least drift for the exact bytes

| In the method | Script | Function |
|---|---|---|
| no plan while a test is missing | `plain_plan.py` | `main`, which asks the sweep first and again after |
| reading the prices, setting the budget | `plain_plan.py` | `read_err`, `plan` |
| a plan that is foretold to lead on every text, not on their mean | `part_sweep.py`, `plain_plan.py` | `cmd_rivals`, `closest`, `ahead_everywhere` |
| a second round of tests from inside the plan, under 3 bits | `part_sweep.py`, `plain_plan.py` | `cmd_near`, `in_doubt`, `in_place`, `second_round` |
| spending the bytes: hull walk, filling the gap, swaps | `bits_pick.py` | `pick`; `clean_ladder` and `hull` prepare the choices |

The planner is a good search, not a proof: `pick` never goes over the budget, but its answer may not be the best possible one.

## Gate: stop a plan that would lose, before the rounding

| In the method | Script | Function |
|---|---|---|
| were all parts tested, and does the plan use only what was tested | `plan_gate.py` | `cmd_run`, `sweep_of` |
| does the plan win against the rivals' finished files at the same size | `plan_gate.py` | `cmd_run`, `beats`, `won` |
| what winning means: clearly overall, not worse on any text | `keep_rule.py` | `judged`, `paired` |
| does the rounding help on three layers alone, on every text | `plan_gate.py` | `cmd_trial`, `trial_layers` |
| is the judging text really unseen | `plan_gate.py` | `overlap` |
| only the plan that passed may be rounded | `plan_gate.py` | `allow`: the rounding script asks it before it writes anything |

## Round: better codes, same bytes

| In the method | Script | Function |
|---|---|---|
| the whole loop, and when it stops | `iq_round.py` | `improve` |
| choosing codes and signs again, a group of columns at a time | `iq_round.py` | `Mat.codes` |
| choosing the scales again | `iq_round.py` | `Mat.scales`, `Mat.restart` |
| the K types, which also have an offset | `iq_round.py` | `MatK` |
| sums that don't fit on the card together: the text is read again for the rest | `hess_hf.py` | `in_passes` |
| how many different inputs a matrix has read | `hess_hf.py` | `note_rows`, `rows_of` |
| a matrix that an earlier file already has at the same type | `iq_round.py` | `put`, `kept` |
| a type's bytes to codes and back | `iq_round.py` | `unpack`, `pack`, `unpack_k`, `pack_k` |

A move is taken only if it lowers $`\mathrm{tr}(\Delta W\,H_{in}\,\Delta W^\top)`$. The rounding looks at the input side only; $`H_{out}`$ was used
for the calculated prices of our earlier files. The goal is the one GSQ has; the search is ours ([CREDITS.md](../CREDITS.md)).

Two published files had one more step, which is not in the program: Glimmer's 10.67 and 11.50 GB files were scaled half-way back to length by [`stretch.py`](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/glimmer-two/stretch.py) with `--part 0.5`.

## Test: against llama.cpp's own files

| In the method | File | Function |
|---|---|---|
| closeness, writing speed, two simple questions | `src/wicktrim/measure.py` | `kld`, `speed`, `sane` |
| better, slower, tie, worse or broken | `src/wicktrim/measure.py` | `compare`, `verdict` |
| KL divergence on the model's own answers only | `wick-kld-answers.sh`, `wick_kld_answers.py` | `answer_mask` |

## All of it, in order

`make` in [`src/wicktrim/make.py`](../src/wicktrim/make.py) is the program: it runs the steps above one after the other. The runs that
made our published files are in [`runs/`](../runs), and [reproduce.md](reproduce.md) says how to repeat them.

## Other scripts

| Also in the scripts folder | For |
|---|---|
| `calib_text.py`, `goal_chats.py`, `ultra_jobs.py` | the text of our large runs |
| `hess_imatrix.py` | an importance matrix from statistics that were already read |
| `gguf_mix.py` | swapping parts between files |
| `hess_rehearse.py`, `hf_verify.py`, `ll_parse_special.sh` | large rented runs: a rehearsal, a download check, chat markers in our engine's tools |

## How the earlier files were priced

Until 24 December 2026 prices were calculated from $`H_{in}`$ and $`H_{out}`$ and checked on a few layers. That ranked parts wrongly too often, so those scripts are gone from here
([how they looked](https://github.com/MouseWurX/WickTrim/tree/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/src/wicktrim/scripts)).
The scripts that rebuilt those old plans went on 25 December. The price tables, plans and scores are still in [`runs/`](../runs/README.md).
