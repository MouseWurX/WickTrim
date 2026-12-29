---
title: GUPPI technical paper
emoji: 🎛️
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
short_description: GUPPI, a memory planner for models on a shared PC
---

# GUPPI: planning and live control for language models on a shared PC

MouseWurX · December 28, 2026 · First draft

> **First draft.** The speeds and memory figures come from Lamplight’s own notes. None was measured again for this paper, and several are single runs.

## Abstract

Local language model engines usually assume they own the machine. On a personal computer they don’t: a browser, a game or a second program takes graphics memory, ordinary memory and cooling while the model is writing.

GUPPI, the Governor of Unified Placement, Paging, and Inference, is the part of the [Lamplight](https://github.com/MouseWurX/lamplight) engine that chooses the settings and keeps adjusting some of them. At load it measures how much memory the model will need, reads what is really free, and picks the chat size, chat memory type, reading step, layer placement and expert cache. While the model runs, it checks memory, spill and heat every two seconds, and slows down or gives memory back when the machine is under strain.

Two results show it at work. With 3 GB of a 16 GB card already held by a test program, counting that memory correctly raised reading speed from about 740 to about 2,630 tokens a second (two runs each, on a build newer than Lamplight release 59). When a program took 6 GB of ordinary memory during a long read, giving cache back inside the step kept at least 2,815 MB free, where the earlier build fell to 193 MB and was stopped (one run each).

It also loses some comparisons. On a quiet PC, tuned llama.cpp read a long prompt about 1.6 times faster on CUDA, although GUPPI wrote faster. On two larger models on a rented card, llama.cpp’s own expert cache won.

Several independent projects are working toward the same goal, on PCs and on phones, and we compare them here. Strata already gives card memory back to other programs while it writes. We found no other general-purpose local engine that combines a measured plan for the whole machine with live control of card memory, ordinary memory and heat.

## How this work was done

I’m not an engineer, and I have no formal training in this field. GUPPI came from trying things on my own computers, keeping what worked, and getting lucky a few times. AI assistants wrote much of the code and helped write this paper.

We looked up most of the related projects in section 8 while writing this paper, after GUPPI was already built. Some of them do parts of this better, and we say where. The projects whose ideas we did build on are credited separately. If we’ve missed earlier work or got something wrong, please tell us and we’ll correct it.

## 1. The problem

A model that fits on an idle PC can stop fitting when something else opens. Three things then go wrong.

- **Graphics memory runs over.** On Windows the driver moves the overflow into shared memory instead of failing, so the model keeps running but reads and writes far more slowly.
- **Ordinary memory runs out.** Large mixture-of-experts models keep most of their experts in ordinary memory. A 6 GB program started in the middle of a long read took free memory under 700 MB in 29 seconds in one of our runs.
- **The machine gets hot.** On a handheld PC (Legion Go), writing fell from 13 to 4 tokens a second, and the device then reset itself.

The usual answer is to set flags by hand: context length, layers on the card, cache type and batch size. Those flags are right for one model, one card and one moment. A poor choice is costly even on an idle machine: starting the reading step at 256 instead of 2,048 cut reading from 1,637 to 299 tokens a second on an RTX 5090 (December 8).

## 2. Overview

GUPPI has two halves inside the engine’s server: a planner that runs before the weights load, and a loop that runs beside the replies.

![GUPPI plans once at load, then checks the machine every two seconds. The shaded steps are where it makes its choices.](graphs/how-guppi-works.svg)

GUPPI has been on by default since December 13, 2026; `LLAMA_GUPPI=0` turns it off. It began as code in the Bob app, outside the engine. The live guard moved into Lamplight on December 1 and the planner on December 6, because only the engine can measure its own memory and act between two decode steps.

## 3. The plan at load

The planner measures memory instead of estimating it from a formula per model. That is why it works on model designs it has no special rule for.

### 3.1 The measured line

The engine lays out the model’s memory without loading any weights, at two chat sizes, *n*<sub>a</sub> and *n*<sub>b</sub>. For each card i this gives the total need N, the chat memory K and the working memory C. The two points give a straight line:

```latex
k_i = \max\!\left(0,\ \frac{K_i(n_b)-K_i(n_a)}{n_b-n_a}\right),\qquad
c_i = \max\!\left(0,\ \frac{C_i(n_b)-C_i(n_a)}{n_b-n_a}\right)
```

```latex
b_i = N_i(n_a) - (k_i+c_i)\,n_a,\qquad
\mathrm{need}_i(n) = b_i + (k_i+c_i)\,n
```

The two sizes are at most 4,096 and 16,384 tokens. When chat memory is stored in fewer bits, k is scaled by the bytes per value, β, against 16-bit storage. One layer is added at 16 bits, because the card turns one layer at a time back to 16 bits to read it. L is the number of layers with chat memory:

```latex
\mathrm{need}_i(n,\beta) = b_i + c_i\,n + k_i\,n\,\frac{\beta}{2} + \frac{k_i\,n}{L}
```

Models whose layers don’t follow one line, such as those with sliding windows, get a separate measurement for each storage type. A draft model or draft head is measured the same way and added.

### 3.2 What is available

```latex
A_i = \max\left(0,\ \mathrm{free}_i - M - \mathrm{LoRA}_i - \mathrm{picture\ reader}_i\right)
```

M is a safety margin, 1,024 MiB by default. A plan fits when every card fits and there is also room for the smallest useful expert cache, F:

```latex
\forall i:\ \mathrm{need}_i(n) \le A_i
\qquad\text{and}\qquad
\sum_i \mathrm{need}_i(n) + F \le \sum_i A_i
```

```latex
F = \min\left(\text{size of all experts},\ \tfrac{1}{4}\,\text{card}\right)
```

**The meaning of “free” matters most on a shared PC.** Windows tells each program how much memory it may use, and in our test that figure left out most of what another program held beyond about 0.8 GB. Since patch 0579, GUPPI asks NVIDIA’s driver for the whole card’s use instead. That patch is newer than release 59 and applies to NVIDIA cards with expert models.

### 3.3 The search

```
read the model file, free card memory and free ordinary memory
step = 2048 on cards of 12 GB or more, 1024 from 6 GB, else 512
if the whole model fits with at least 32K of chat:
    keep all weights on the card
else if it has experts:
    experts go to ordinary memory, with a cache on the card
    if ordinary memory is short:
        keep whole expert layers on the card, up to half of it
        if still short, read experts from the drive through a memory cache
measure the line; size the guesser
for each chat memory type, sharpest first:
    n = longest chat that fits (binary search, then rounded to 1024)
pick the sharpest type whose n is within 10% of the longest
dense model still squeezed: halve the step down to 512,
    then move layers off the card
measure the chosen plan for real; if over, n = 3n/4, up to 24 tries
raise the largest step while its extra memory is at most 1/8 of the card
give whatever is left to the expert cache
```

The chat aims for the model’s trained length when everything is on the card. With experts in ordinary memory it aims at 64K, since a bigger expert cache helps speed more than a longer chat.

### 3.4 Drafting

A draft head guesses the next few tokens and the model checks them. That pays only when experts are quick to reach. GUPPI estimates the share of experts that will sit on the card, where E is the size of all experts and *E*<sub>kept</sub> the part placed there by layer:

```latex
s = \min\left(1,\ \frac{E_{\mathrm{kept}} + \sum_i (A_i-\mathrm{need}_i)}{E}\right)
```

Below s = 0.5 the draft head stays off. The run behind this rule wrote 39.9 tokens a second with drafting and 55.4 without.

### 3.5 Checking the plan

After loading, the engine compares real use with the plan. If the card is over, it restores the settings it was given and plans again with a larger margin, at most twice:

```latex
M' = M + \mathrm{overage} + 512\ \mathrm{MiB}
```

## 4. The live loop

A timer adds a task to the server’s queue every 2,000 ms. The server runs it between decode steps, so a change never lands in the middle of a calculation. The rules sit in one function that takes readings and returns actions, which lets the tests feed it made-up machines.

| Part | When it acts | What it does | Default |
| --- | --- | --- | --- |
| Memory cache of experts read from the drive | Free memory falls 256 MiB below the 3,072 MiB line | Gives back the shortfall plus 512 MiB; grows again after 60 s with room | On |
| Pressure inside a long step | Same line, checked at least 250 ms apart | Gives cache back before the step ends | On |
| Saved chats | Same line | Dropped before anything else | On |
| Experts mapped from the file | Same line | Pages released, at most every 10 s | On |
| Card guard | Under 512 MiB free on the card, or over 512 MiB in shared memory, before a large read | Caps the reading step at 256 | On |
| Spill watch | Idle, with over 256 MiB spilled or the card short | Shrinks the expert cache and rebuilds the working memory, at most twice per load | On |
| Heat, level 1 | 88 °C, or writing under 60% of its best for 3 checks | Rests as long as each step took (half speed) | On |
| Heat, level 2 | 94 °C | Rests four times as long (a fifth of the speed) | On |
| Step tuner | During reads | Doubles the step while speed holds at 97% or better, then keeps the fastest | On |
| Game mode | Free card memory drops by over 1,024 MiB for 2 checks | Parks the reply and leaves the card; returns after 30 s clear | Off |
| Pinned experts | Free memory under the line | Moves pinned experts back to file pages | Off |

### 4.1 Ordinary memory

With free memory A, line L = 3,072 MiB and cache size S, the amount given back in one check is:

```latex
\mathrm{give} = \min(S,\ L - A + 512)\quad\text{when } A < L - 256
```

The cache grows by at most 1,024 MiB a check. It waits until A has stayed above L + 4,096 for 60 s, and 60 s have passed since the last cut. The gap between the two limits stops it from swinging back and forth.

### 4.2 Heat

A step that took t is followed by a rest r, so speed falls to t / (t + r):

```latex
r = 0,\ t,\ 4t \quad\Rightarrow\quad \text{speed} = 1,\ \tfrac12,\ \tfrac15
```

It steps down one level after 60 s of cool readings. The slowdown rule also covers machines with no temperature sensor. Where there is one, it needs at least 73 °C as well, so an ordinary slow patch isn’t mistaken for heat.

### 4.3 Moving without losing the reply

Several actions need the working memory rebuilt at a new size. The engine copies each open chat’s memory out, rebuilds with the weights still loaded, and copies the chats back. Game mode uses the same path: it keeps the half-written reply in ordinary memory while the game runs, then finishes it.

### 4.4 What the loop does not do

- With default settings it does not leave the card when a game starts.
- It does not shrink the expert cache in the middle of a reply. It waits for an idle moment, and only the reading step is capped until then.
- The expert cache does not grow back when the other program leaves. That takes a new load.
- When all experts fit in ordinary memory they are pinned there, and by default they are not given back.
- It does not detect another program using the processor or the card’s computing time.
- It never shortens a chat that is already loaded.

## 5. Hooks in the code

Most of GUPPI is one file, `server-guppi.cpp`, with 3,147 lines. It touches llama.cpp’s own code in a few places. Paths are under `llama.cpp/` in the [Lamplight repository](https://github.com/MouseWurX/lamplight/tree/227db9d2) at commit `227db9d2` (base llama.cpp b12359).

| Hook | File | What happens there |
| --- | --- | --- |
| `guppi_plan_load` | `tools/server/server.cpp:735` | Runs just before the model loads and fills in the settings |
| Plan again | `tools/server/server.cpp:740` | Up to two more tries if the card is over |
| `guppi_measure_at`, `guppi_fit_line`, `guppi_predict`, `guppi_fits` | `tools/server/server-guppi.cpp:589` to `698` | The measured line and the fit test |
| `guppi_card_check` | `server-guppi.cpp:3009`, called at `server-context.cpp:2870` | Compares real use with the plan; refuses a load over by more than 256 MiB |
| `guppi_start` | `tools/server/server-context.cpp:2244` | Settles the card, then starts the timer |
| `guppi_tick` | `server-context.cpp:1957`, called at `5538` | Gathers readings and applies the actions |
| `guppi_live::tick` | `server-guppi.cpp:2806` | The rules: readings in, actions out |
| `guppi_move` | `server-context.cpp:1799` | Rebuilds working memory and keeps open chats |
| `guppi_steps` | `server-guppi.cpp:3079` to `3129` | The reading step tuner |
| Live guard | `src/llama-live-guard.cpp` | Checks the card before a large read |

A program can ask what GUPPI chose, or tell it that a game has started:

```
POST /context {"guppi": true}
POST /context {"guppi_game": true}     # false, or "auto"; needs LLAMA_GUPPI_GAME=1
```

Settings are read once at load. At this commit GUPPI overrides the chat size, chat memory type and reading step flags, while most environment keys set by hand win. Release 60 is meant to let a hand-set value win everywhere.

## 6. What can change the words

GUPPI’s live actions don’t lower the precision of the weights or the chat memory. A few choices can still change the exact words.

| Action | Same words? | Why |
| --- | --- | --- |
| Resting for heat | Yes | It only waits |
| Giving ordinary memory back | Yes | The same experts are read again from the file |
| Parking a reply for a game | Yes, by design | The chat’s memory is saved and restored; checked with a stand-in card only |
| Changing the reading step | Not always | Numbers are added in a different order, which can tip a close choice |
| 8-bit chat memory, chosen at load | Not always | Slightly rounded; stays fixed after loading |
| Continuing on the processor (`LLAMA_GUPPI_GAME=cpu`) | No | Different arithmetic from the card |
| Turbo: 2 to 4-bit chat memory | No | Lossy, off by default |

Different words are not necessarily worse words. No quality test of GUPPI’s step changes was found in the notes.

## 7. Measured results

GUPPI gives memory back when asked to, but no run yet measures its effect on the other program. Unless a row says otherwise, the machine is a desktop with an RTX 5070 Ti 16 GB and 32 GB of ordinary memory, on Windows. Speeds are tokens a second, and most rows are one or two runs.

### 7.1 With something else using the machine

In these tests the “other program” is a small test program that takes memory and holds it. It uses neither the processor nor the card’s computing time.

**3 GB of card memory taken; Qwen 4 35B, CUDA, December 27** (commit `794d93bf4`, not in release 59)

| Case | Reading 4K | Writing: code, explanation, summary | Same words as a free card |
| --- | --- | --- | --- |
| Nothing held | 3,532 | 198 / 189 / 131 | Reference |
| Held before load, old count, run 1 | 737 | 161 / 150 / 92 | 1 of 3 |
| Held before load, old count, run 2 | 743 | 188 / 187 / 112 | 1 of 3 |
| Held before load, true count, run 1 | 2,628 | 172 / 157 / 120 | 3 of 3 |
| Held before load, true count, run 2 | 2,638 | 178 / 157 / 121 | 3 of 3 |
| Taken after load, true count | 594 | 139 / 122 / 70 | 0 of 3 |

Counting correctly at load recovers most of the reading speed. Writing did not clearly change. Memory taken **after** load still hurts: reading fell to a sixth of its free speed. On Vulkan the two counts were level. A dense model overfilled the card either way.

**6 GB of ordinary memory taken during a long read; Mistral 5 Nano 95B, partly read from the drive, December 21**

| Build | Least free memory | Result |
| --- | --- | --- |
| Gives back between steps only (`7d42a5304`) | 193 MB | Stopped by the test’s safety limit |
| Also gives back inside a step (`4e2fa41f8`, in release 54 and later) | 2,815 MB | Finished |

The second build wrote 10.2 / 5.3 / 5.5 under pressure and 9.9 / 7.6 / 8.2 without it. This is one run of each, and it applies only to experts read from the drive.

**6 GB taken while experts are pinned; Qwen 4 35B, December 24.** This feature is off by default. Four of six runs finished with the same words, and two were stopped. Free memory still fell to between 0.4 and 1.1 GB, against a goal of 3 GB. No run took the memory with the feature off, so its gain is not measured.

**Ten saved chats, no other program; Qwen 4 35B, December 27** (patch 0576, in release 59)

| Case | Least free memory without | With | Chats read again, with |
| --- | --- | --- | --- |
| CUDA, four at once (two runs each) | 661 MB, stopped; 745 MB | 2,762 and 2,727 MB | 7 and 6 of 10 |
| CUDA, one at a time | 1,204 MB | 2,796 MB | 5 of 10 |
| Vulkan, four at once | 646 MB, stopped | 2,872 MB | 6 of 10 |

The price is waiting for dropped chats to be read again. With four at once on CUDA, the mean time to finish a reply rose from 1.4 s to about 2.0 s.

### 7.2 Planning on a quiet machine

| Test | Before or by hand | GUPPI | Date (2026) |
| --- | --- | --- | --- |
| Qwen 4 35B on the 16 GB card, writing | 40 at 256K chat; 96 at 64K | 65 at 315K chat | December 6 |
| 27B model on an RTX 5090 held to 16 GB, chat length | 48K | 57K, matching the plan to the MiB | December |
| Same model with its draft file, chat length | 4K | 26.6K, within 85 MiB of the plan | December |
| Eight chats at once, Vulkan, total writing | 56 | 126 (two runs) | December 22 |
| Eight chats at once, CUDA, total writing | 119 | 196 | December 22 |

The hand-set 64K run in the first row was faster than GUPPI’s plan, because GUPPI chose a much longer chat. Since December 13 it aims at 64K when experts sit in ordinary memory, and gives the rest of the card to the expert cache.

### 7.3 Speeds with every setting left to GUPPI

Measured December 27 on the same card with CUDA, one chat, on a work build close to release 59. Each figure is the average of two runs, except Mistral 5 Nano, which is one run from December 24 on an older build.

| Model file | Writing, by task | Reading | Chat |
| --- | --- | --- | --- |
| Qwen 4 35B, 3-bit (WickTrim) | 132 to 199 | 3,510 to 3,575 | 64K |
| Glimmer 1.5 30B, 11.5 GB | 113 to 124 | 1,808 to 1,888 | 99K |
| Mistral 5 Nano 95B, 2-bit | 68 to 73 | Not listed | Not listed |

These show what the plan delivers. They are not a comparison.

### 7.4 Against llama.cpp on a quiet machine

Qwen 4 35B at 3 bits with drafting, 64K chat, a 48,000-token read and then three replies. Lamplight is at commit `d9abed06d` (release 54 and later) and llama.cpp at `b13565`, which uses `--fit` by default. “Tuned” adds a reading step of 2,048.

| CUDA, December 21 and 22 | Writing code | Reading 48K | Three replies |
| --- | --- | --- | --- |
| GUPPI, day 1 | 169 | 2,368 | 114 / 120 / 121 |
| GUPPI, day 2 | 173 | 2,556 | 118 / 123 / 129 |
| llama.cpp, day 1 | 134 | 607 | 86 / 84 / 94 |
| llama.cpp tuned, day 1 | 133 | 4,026 | 103 / 87 / 93 |
| llama.cpp tuned, day 2 | 129 | 4,101 | 102 / 90 / 102 |
| Lamplight with GUPPI off, tuned, day 2 | 108 | 3,436 | 71 / 74 / 74 |

GUPPI wrote faster in every step. Tuned llama.cpp read the long prompt 1.6 to 1.7 times faster. On Vulkan the writing results were mixed, and GUPPI’s own reading speed varied from 1,821 to 568 between days.

**Where llama.cpp’s expert cache won.** On a rented L40S held to 16 GB, llama.cpp with `--moe-cache-fit` beat GUPPI in every pair:

| Model | GUPPI writing, latest paired build | llama.cpp writing |
| --- | --- | --- |
| Mistral 5 Nano 95B, 4-bit | 35 / 37 / 34 | 53 / 55 / 52 |
| Hy4.1 flash, 2-bit | 23 / 25 / 22 | 26 / 27 / 24 |

A later Lamplight build reached 50 / 52 / 48 on the first model, with no llama.cpp run beside it. On the desktop, with the 2-bit file of the same model, GUPPI wrote 53 / 51 / 54 against 34 / 29 / 34, and held a 64K chat against 8K. That is one run each.

### 7.5 What planning costs

Planning takes about 2 to 11 seconds of each load: 4.1 to 4.4 s for Qwen 4 35B on CUDA, over 25 or more runs. If a plan doesn’t hold, a second plan and a second load are added.

### 7.6 The rules, checked with a stand-in card

We ran `lamplight/tests/guppi.py` at commit `227db9d2` on December 28, 2026, on a processor with a pretend card and a tiny made-up model. All 195 checks passed.

They include a 2,500-word-piece reply parked while a pretend game took 3,000 MiB, then finished with the same words, and heat rests that never changed the words. This shows that the rules do what section 4 says. It shows nothing about speed or a real card.

## 8. Independent efforts toward the same goal

Many groups reached the same idea separately: a local model has to share its machine. Each project below covers something the others don’t.

| Project | Runs on | Plans at load | Reacts while running to | How it differs from GUPPI |
| --- | --- | --- | --- | --- |
| **GUPPI** (Lamplight) | PC cards, many model families | Yes, from measured memory | Card memory, ordinary memory, heat |  |
| [Strata](https://github.com/Niko1221/Strata) | PC, one NVIDIA card, Inkling models | Yes | Card memory | Acts between writing steps without a rebuild, and takes memory back when the other program leaves. GUPPI does neither |
| [Basalt](https://github.com/jesdga95/basalt) | PC | Yes | Ordinary memory | Holds new requests, and stops a reply only when memory is critical |
| [FreeToken](https://arxiv.org/abs/2608.16157) | PC | Yes | Card memory, when an app asks | Resizes on request, not by itself |
| [Apto](https://arxiv.org/abs/2611.01859) | PC with a 16 GB card | Not described | A busy processor or card | Moves expert work between processor and card. GUPPI does not |
| [ARGUS](https://arxiv.org/abs/2612.27983) | Galaxy S25, Jetson board | Not described | Memory, processor, graphics chip, heat, game frame rate | Protects the game’s frame rate, and may lower chat memory precision after a quality check |
| [mzCache](https://arxiv.org/abs/2609.01338) | Android phones | Not described | Memory pressure | Specialises in restoring memory quickly after the phone has taken it |

The engines were read at fixed versions on December 28, 2026, and none was run for this comparison. “Not described” means we did not find it in what we read.

### What they share

All of them treat free memory or computing time as something that changes after loading, and act inside the engine, where they can change its work. Strata, Basalt and GUPPI also share a design: act below one limit, and wait for a higher one before taking memory again, so the engine doesn’t swing back and forth.

### Where they differ

- **Strata is ahead on live card memory.** It checks every 500 ms, gives back its least-used experts, and grows again later. GUPPI waits for an idle moment, rebuilds, and stays small until the next load.
- **Apto is ahead on a busy processor.** It reports writing 3.45 times faster than its baselines beside other processor work. GUPPI doesn’t schedule computing time at all.
- **ARGUS is ahead on protecting the other program.** A 3D game kept at least 95.6% of its frame rate, against 41.9% beside llama.cpp. GUPPI has no such measurement.
- **GUPPI covers more at once.** One planner handles chat size, precision, reading step, placement and drafting, and one loop handles both kinds of memory and heat, on CUDA and Vulkan.
- **GUPPI’s live actions keep the precision** and accept lower speed instead. ARGUS trades some precision for room.

### Other related work

- **Heat:** [GreenDynaMix](https://arxiv.org/abs/2611.31737), [EnerInfer](https://arxiv.org/abs/2606.23001), [CoolFill](https://arxiv.org/abs/2612.28004) and [ThermE](https://arxiv.org/abs/2610.00267) manage temperature and publish measurements. Only ThermE’s abstract was read. Among the local engines searched, none was found that slows down for heat.
- **Protecting the app on screen:** [Sereno](https://www.usenix.org/system/files/osdi26-xin.pdf) and [EdgePace](https://arxiv.org/abs/2610.37307) give way to other work on shared memory.
- **Moving memory inside the engine:** [Infmem](https://arxiv.org/abs/2612.32023) shifts memory between weights and chat as the workload changes. Only its abstract was read.
- **Reacting to a changing load:** [ATSInfer](https://arxiv.org/abs/2607.10183) splits a model between processor and card tensor by tensor, and moves tensors according to the load. Only its abstract was read.
- **Planning at load:** llama.cpp’s `--fit` and `--moe-cache-fit` choose placement, cache size and step from free memory. No live change was found. Ollama and LM Studio also place layers automatically.
- **Tools outside the engine:** resource-broker, GPU Game Mode, GamePause and llm-valet stop or unload the model when a game or heavy load appears. None was found to resume a reply it had cut off.

### Ideas GUPPI and its engine build on

These are sources, not parallel efforts. The table lists ideas Lamplight built on, and says where code was ported or adapted.

| Project | Idea |
| --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) | The engine itself; the measuring pass without weights; expert lookup inside the graph (ported); lending spare reading memory to experts |
| [Avalon](https://github.com/freriadoc/Avalon) (MIT) | The memory cache of experts, borrowed reading, fitting the step |
| Strata-HotRod (MIT) | The idea of look-ahead for experts; the plain look-ahead is Lamplight’s own implementation. The optional learned correction, off by default, is adapted in part from HotRod’s code |
| PolyStrata (MIT) | Releasing pinned experts while running |
| [chonk.cpp](https://github.com/V3sr/chonk.cpp) (MIT) | Routing ahead (off by default) |
| [FLYX](https://github.com/enwove/flyx) (Apache-2.0) | Exact drafting rounds on CUDA, including ported kernels |

### What may be new

The claim the evidence supports is a combination, not a first:

> GUPPI combines a measured, whole-machine memory plan with live control of card memory, ordinary memory and heat in one general-purpose local inference engine. Earlier systems address these parts separately, and we found none that combines all of them.

Parking a half-written reply for a game and finishing it with the same words may also be new. Its present form has never run on a real card, so it stays out of the claim until it has.

This is not a full literature review. We last searched on December 28, 2026, just before publishing.

## 9. Limits and what went wrong

- **The effect on the other program was never measured.** There is no game frame rate and no speed of another program. For now this paper can speak only for the model’s side.
- **Game mode is unproven on a real card.** The one early trial, on December 6, left 4.2 GB on the card and changed the words. It was then rewritten, and the new form has passed only with a pretend card.
- **Heat rests are unproven.** No run compares them on and off, and they have not been tried on a handheld or a laptop. The 88 and 94 °C limits are a first guess from one handheld.
- **Counting other programs’ card memory** is on only for expert models on NVIDIA cards under CUDA. On a dense model it cut the chat from 99K to 4K tokens and the card was still overfilled.
- **The first default-on version planned too much.** On December 13 its plans ran 0.8 to 1.7 GB over the card, which is why the rules changed.
- **Lending empty chat memory to experts lost.** It wrote 16 to 33 tokens a second against 44 without it, so it stays off.
- **The plan predicts memory, not speed.** Its limits, such as the 1,024 MiB margin and the 64K chat, came from tests on a few machines.
- **It can’t rescue a model that is too big.** DeepSeek V4.1 Flash with 32 GB of ordinary memory wrote about 2 tokens a second, because the drive is the limit.

## 10. The experiment still missing

This paper still needs one table: the same model under the same outside load, with GUPPI, with GUPPI off, and with stock llama.cpp. None of it has been run yet.

**Setups to compare**

1. Lamplight with GUPPI, defaults
2. Lamplight with GUPPI’s plan but the live loop off, to separate the two halves
3. Lamplight with `LLAMA_GUPPI=0`
4. Current llama.cpp with `--fit` and `--moe-cache-fit`
5. Strata, the closest engine, on a model that both can run

**Loads, each started before loading and again in the middle of a reply**

1. Nothing else running
2. A program holding 3 GB, then 6 GB, of the card
3. A program holding 6 GB of ordinary memory
4. A busy processor
5. A real game, with its frame rate recorded
6. A long run that heats the machine

**What to record**

- Reading and writing speed, before, during and after the load
- Least free card and ordinary memory, and any spill
- Game frame rate and its slowest 1%
- Whether the reply finished, and whether its words match a quiet run
- Seconds until speed recovers

Run each cell at least five times in mixed order, and report the spread. One expert model and one dense model would be enough to start. If GUPPI loses a row, we will print it.

## Sources

- **Code:** [Lamplight at commit `227db9d2`](https://github.com/MouseWurX/lamplight/tree/227db9d2), December 28, 2026; the newest release is 59 (`lamplight-59b12359`, December 27)
- **Results:** Lamplight’s [`PATCHES.md`](https://github.com/MouseWurX/lamplight/blob/227db9d2/lamplight/PATCHES.md), entries 0175, 0287, 0324, 0325, 0328, 0341, 0342, 0386, 0387, 0392, 0393, 0423, 0427, 0498, 0501, 0576 and 0579, the model speed notes of December 27, and Lamplight’s source notes for this paper of December 28. Sections 7.1, 7.4 and 7.5 come from raw logs as Lamplight reports them; 7.2 comes from notes
- **Tests:** `lamplight/tests/guppi.py`, `guppi-mtp.py` and `live-guard.py`, which run on a processor with a stand-in card
- [ARGUS: Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983)
- [Apto: Self-Adaptive CPU-GPU Hybrid MoE Inference on Shared PCs](https://arxiv.org/abs/2611.01859)
- [mzCache](https://arxiv.org/abs/2609.01338)
- [Infmem](https://arxiv.org/abs/2612.32023) (abstract only)
- [CoolFill](https://arxiv.org/abs/2612.28004)
- [GreenDynaMix](https://arxiv.org/abs/2611.31737)
- [ThermE](https://arxiv.org/abs/2610.00267) (abstract only)
- [ATSInfer](https://arxiv.org/abs/2607.10183) (abstract only)
