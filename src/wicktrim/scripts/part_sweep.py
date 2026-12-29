#!/usr/bin/env python3
"""Squeeze every part of the model alone, at every size it can be written in, and measure what that does to its answers.

    part_sweep.py build  --llama LLAMA_CPP_SOURCE --bin BUILD/bin --out part_sweep
    part_sweep.py arms   --ref REF.gguf --imatrix IM.gguf --dir SWEEP --config HF_DIR/config.json [--eye EYE.gguf --eye-imatrix EYE-IM.gguf] [--also IQ1_M] [--squeezed-start]
    part_read.py or part_sweep --ref REF.gguf --arms SWEEP/arms.tsv --out SWEEP/sweep.tsv --imatrix IM.gguf --words wiki=.. --words code=.. ...
    part_sweep.py count  --ref REF.gguf --imatrix IM.gguf --dir SWEEP           what is tested and what is missing, from the files
    part_sweep.py prices --ref REF.gguf --imatrix IM.gguf --dir SWEEP --out prices.tsv
    part_sweep.py mixes  --dir SWEEP --ref REF.gguf --mix NAME=types.lines ...      then part_sweep again with SWEEP/mixes.tsv and mixes-scores.tsv
    part_sweep.py check  --ref REF.gguf --imatrix IM.gguf --dir SWEEP --prices prices.tsv --mix NAME=types.lines ...
    part_sweep.py choose --ref REF.gguf --imatrix IM.gguf --dir SWEEP --prices prices.tsv [...] --mix PLAN=types.lines [...]     which plan's whole model bears out what it was foretold
    part_sweep.py near   --ref REF.gguf --imatrix IM.gguf --dir SWEEP --prices prices.tsv --lines plan.lines        a second round of tests, from inside that plan
    part_sweep.py agree  --dir SWEEP                                            the two readers on the same tests
    part_sweep.py require --ref REF.gguf --imatrix IM.gguf --dir SWEEP --prices prices.tsv        right before a plan is made
    part_sweep.py cover  --ref REF.gguf --imatrix IM.gguf --dir SWEEP --prices prices.tsv --lines types.lines

Prices that are only calculated have ranked layers wrongly twice: by up to 702 times on Glimmer, and by 100 to 300 times on Dory2, whose
eight files all came out 2 to 4 times worse than another maker's. So there is one sweep, and no shorter one:

 - Every matrix of every layer, the embeddings and the output layer are squeezed alone, at every size that fits their rows. A price is that
   test's own score. Nothing is calculated, scaled, shared out between layers or read off between two sizes.
 - A plan may only use sizes a matrix was tested at. One missing score, and there are no prices and no plan (exit 3).
 - What can't be squeezed is named with its reason and stays at full size: rows of numbers without a second dimension, matrices llama-quantize
   never touches, and matrices the engine does not load to read text (they can't be measured, so they are not squeezed).
 - A model that can see has a second file, its picture reader (--eye, what llama.cpp calls mmproj). Every matrix in it is tested too, and every test is also
   read on questions about pictures. Whether the model can see is what its own config says, and `arms` stops if the picture reader is not given.
 - `count` works the list out again from the model's own file, not from the sweep's. The other commands start with it.
 - Models with experts: a part is tested with the experts that the full model picked. Free picks flip at any change, which is one start-up
   error a file, not one a part. Whole plans pick for themselves, and `check` holds the sum of the parts against those.
 - `check` holds the summed prices against real mixed plans. Off by more than 1.5 times, after one common factor, or two plans in the wrong
   order, and the exit code is 3: no plan from these prices. It also looks at each half of the layers, on every text. If the first half is priced up to 2
   times too high or too low against the last, there is a second table with that put right, and both get a plan. Past 2 times it stops.
 - `choose` reads the whole model as each plan would make it, all matrices squeezed at once, and keeps the plan that costs least there. If that is more
   than 1.5 times what was foretold, on any text, there is no plan.
 - --squeezed-start: --ref is a finished file (Q8_0, Q6_K, Q5_K_M ...) because the full weights don't fit in this computer. The parts are squeezed from it and
   scored against it, and the plan is then used to make the file from the full weights, somewhere else or a piece at a time: a file made from the start itself
   came out 1 to 5% worse from Q6_K or Q5_K_M and 32 to 55% worse from MXFP4. Such a start can't show what a size as fine as its own costs, it looks free. So
   those tests are read like the others, but not believed: the price is that of the last coarser size, times how much smaller plain rounding makes the error
   (ROUGH). They do show what the engine's own rounding adds to every test of that part, and that comes off. On Qwen3 0.6B and Granite 3.1 1B, at 2.5 to 3.7 bits, plans made this way were level with those from the full weights (docs/studies.md).
 - `near` is a second round of tests, on top of the first and never instead of it. In a hard-squeezed model errors work on each other, and a part tested
   alone can't show that. So parts are tested again from inside the chosen plan: everything squeezed as planned, and one part moved up to two sizes
   up or down. Only parts for which another size nearly won are tested again. `in_place` puts the two rounds together.
"""

import argparse, glob, hashlib, json, math, os, re, shutil, subprocess, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
STOP = 3
# every type llama-quantize can write a matrix in, but three new ones that few programs can run yet: NVFP4, F8_E4M3 and PTQ1_0
TYPES = "Q1_0 IQ1_S TQ1_0 IQ1_M IQ2_XXS TQ2_0 Q2_0 IQ2_XS IQ2_S Q2_K IQ3_XXS IQ3_S Q3_K IQ4_XS MXFP4 Q4_K IQ4_NL Q4_0 Q4_1 Q5_K Q5_0 Q5_1 Q6_K Q8_0"
# weights and bytes of one block
BLOCK = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q4_0": (32, 18), "Q4_1": (32, 20), "IQ4_NL": (32, 18), "MXFP4": (32, 17), "Q2_0": (64, 18), "Q6_K": (256, 210), "Q5_K": (256, 176), "Q4_K": (256, 144), "Q3_K": (256, 110), "Q2_K": (256, 84), "IQ4_XS": (256, 136), "IQ3_S": (256, 110), "IQ3_XXS": (256, 98), "IQ2_S": (256, 82), "IQ2_XS": (256, 74), "IQ2_XXS": (256, 66), "IQ1_M": (256, 56), "IQ1_S": (256, 50), "TQ1_0": (256, 54), "TQ2_0": (256, 66), "Q1_0": (128, 18), "NVFP4": (64, 36), "F8_E4M3": (1, 1), "PTQ1_0": (128, 28),
}  # fmt: skip
# plain rounding error, as a share of what is there: random numbers, squeezed once with uneven importance. Only used for a squeezed start (finer)
ROUGH = {
    "TQ1_0": 0.652, "TQ2_0": 0.652, "PTQ1_0": 0.589, "Q2_0": 0.515, "Q1_0": 0.36, "IQ1_S": 0.214, "IQ1_M": 0.176, "IQ2_XXS": 0.102, "IQ2_XS": 0.0772, "Q2_K": 0.0642, "IQ2_S": 0.056, "IQ3_XXS": 0.0278, "Q3_K": 0.0195, "IQ3_S": 0.0164, "MXFP4": 0.0132, "NVFP4": 0.00907, "Q4_0": 0.00635, "IQ4_XS": 0.00543, "IQ4_NL": 0.00533, "Q4_K": 0.00464, "Q4_1": 0.00452, "Q5_0": 0.00156, "Q5_K": 0.00118, "Q5_1": 0.00106, "F8_E4M3": 0.000702, "Q6_K": 0.000282, "Q8_0": 2.86e-05,
}  # fmt: skip
FULL = ("F32", "F16", "BF16")
NEEDS_IM = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS")  # llama-quantize refuses these without importance data
START = "start"  # the mix with every part at its biggest size. A model with experts needs it
TWICE = 0.5  # whole plans at under this share of the sum of their parts: something that is there once was counted in every part. Not a setting
TILT = 2.0  # how far the two halves of the layers may be priced apart and still be put right. Not a setting
TEXTS = ("wiki", "code", "medicine", "science", "math", "tools", "long")  # every test is read on all of them, or it does not count. More can be asked for, never fewer
PICTURES = "pictures"  # and on this one, if the model can see
OFF = 1.5  # how far the summed prices may be from real plans. Not a setting
STEPS = 2  # the second round: how many sizes up and down a part is moved
HALF = 0.5  # how much of what the second round says differently goes into a price
ASIS = "as planned"  # the plan itself, read by the same reader as its moves
NEARLY = 0.2  # and only if one of those costs under this share of its price more than the size in the plan
# what llama-quantize leaves at full size whatever it is asked (src/llama-quant.cpp, tensor_allows_quantization)
KEPT = re.compile(r"_norm\.weight$|ffn_gate_inp\.weight$|ffn_gate_tid2eid|engram_gate\.weight$|altup|laurel|per_layer_model_proj|ssm_conv1d|shortconv\.conv|position_embd|token_types|conv2d_spatial|conv_dw|indexer\.k_proj")
SIGHT = ("vision_config", "vision_tower", "visual", "vision_model", "mm_vision_tower", "img_processor")  # a config with one of these is of a model that can see
LOOKS = re.compile(r"(^|[._])(visual|vision|vit|image|img|patch_embed|multi_modal_projector|mm_projector)[._]")
LAY = re.compile(r"blk\.(\d+)\.(.+)$")


def say(*x):
    print(*x, flush=True)


def stop(*x):
    say("PART SWEEP: STOP.", *x)
    sys.exit(STOP)


def tensors(path):
    """{name: (row length, rows, dimensions, type)} of a GGUF, all its parts"""
    import gguf

    out = {}
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    for p in [path.replace(m[0], f"-{i:05d}-of-{m[2]}.gguf") for i in range(1, int(m[2]) + 1)] if m else [path]:
        for t in gguf.GGUFReader(p).tensors:
            ne = [int(x) for x in t.shape]
            while len(ne) > 1 and ne[-1] == 1:
                ne.pop()
            out[t.name] = (ne[0], math.prod(ne[1:]), len(ne), t.tensor_type.name)
    return out


def quant(t):
    return BLOCK.get(t)


def nbytes(w, rows, t):
    b, s = quant(t)
    return w // b * s * rows


def bits(t):
    b, s = quant(t)
    return 8 * s / b


def fits(w, types):
    return [t for t in types if quant(t) and w % quant(t)[0] == 0]


def important(path):
    if not path:
        return set()
    import gguf

    return {t.name[: -len(".in_sum2")] for t in gguf.GGUFReader(path).tensors if t.name.endswith(".in_sum2")}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def read_lines(path):
    """{tensor: TYPE} from llama-quantize's --tensor-type-file lines"""
    out = {}
    for l in open(path, encoding="utf-8"):
        m = re.fullmatch(r"\^?(.+?)\$?=(\w+)", l.strip())
        if m:
            out[m[1].replace("\\", "")] = m[2].upper()
    return out


# --- what to measure ----------------------------------------------------------------------------------------------------


def lay_out(T, types, have, squeezed=False):
    """T: tensors(). have: tensors with importance data. -> ({test: (tensor, TYPE)}, {tensor that is never squeezed: reason}, {tensor: why some sizes can't be written})"""
    tests, full, less = {}, {}, {}
    for n, (w, r, d, ty) in T.items():
        if ty.startswith("I") and ty[1:].isdigit():
            full[n] = "whole numbers, not weights"
        elif ty not in FULL and not squeezed:
            stop(f"{n} holds {ty}. The sweep wants the model in full numbers (or --squeezed-start, if those don't fit in this computer)")
        elif d < 2:
            full[n] = "one row of numbers"
        elif KEPT.search(n):
            full[n] = "llama-quantize never squeezes it"
        else:
            can = [t for t in fits(w, types) if t not in NEEDS_IM or n in have]
            if left := [t for t in fits(w, types) if t not in can]:
                less[n] = f"no {', '.join(left)}: llama-quantize refuses it without importance data"
            if not can:
                full[n] = "its rows fit no smaller type"
            tests.update({f"one|{n}|{t}": (n, t) for t in sorted(can, key=bits)})
    return tests, full, less


def asked(d):
    """what `arms` was told about this sweep: the sizes added to the usual ones, the texts added to the usual ones, and the picture reader"""
    p = os.path.join(d, "sweep.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def sees(config):
    """can the model see? Its own config says so, or the names of its weights beside it: a config may use a word this list doesn't know"""
    c, d = json.load(open(config, encoding="utf-8")), os.path.dirname(os.path.abspath(config))
    names = []
    for f in sorted(f for f in os.listdir(d) if f.endswith(".safetensors")):
        with open(os.path.join(d, f), "rb") as h:   # 8 bytes: how long the list of weights is, then the list
            names += json.loads(h.read(int.from_bytes(h.read(8), "little")))
    return any(k in c for k in SIGHT) or any(LOOKS.search(n) for n in names)


def apart(types, E):
    """a plan's types as (the model's own file, its picture reader). E: eye_of()"""
    return {n: t for n, t in types.items() if n not in E}, {n: t for n, t in types.items() if n in E}


def eye_of(d):
    """the names of the picture reader's weights, empty for a model that can't see"""
    return set(tensors(asked(d)["eye"])) if asked(d).get("eye") else set()


def all_tensors(ref, d):
    """the model's own list: its file, and its picture reader's"""
    T, eye = tensors(ref), asked(d).get("eye")
    E = tensors(eye) if eye else {}
    if x := [n for n in E if n in T]:
        stop(f"{x[0]} is in both the model and its picture reader")
    return {**T, **E}


def layout_of(a):
    """the tests this model needs, worked out from its own files"""
    told = asked(a.dir)
    if not (have := important(a.imatrix)):
        stop(f"{a.imatrix} holds no importance data, and without it the smallest sizes can't be tested")
    if told.get("eye"):
        if not (seen := important(told.get("eye_imatrix"))):
            stop("there is no importance data for the picture reader (part_sweep --eye-sums makes it)")
        have |= seen
    return (T := all_tensors(a.ref, a.dir)), *lay_out(T, list(dict.fromkeys(TYPES.split() + told.get("also", []))), have, told.get("squeezed", False))


def cmd_arms(a):
    also = a.also.upper().split()
    if odd := [t for t in also if t not in BLOCK or bits(t) >= 16]:
        stop(f"--also: {odd[0]} is no size to squeeze to")
    if sees(a.config) != bool(a.eye):
        stop("this model can see: its picture reader has to be tested too (--eye, from convert_hf_to_gguf.py --mmproj)" if not a.eye else "--eye: this model's config names no part that looks at pictures")
    held = {n: t for n, (_, _, _, t) in tensors(a.ref).items() if t in BLOCK and t not in FULL}
    if bool(held) != a.squeezed_start:
        stop(f"{a.ref} is a squeezed file ({next(iter(held))} holds {next(iter(held.values()))}). If the full weights don't fit in this computer, say --squeezed-start" if held else f"--squeezed-start: {a.ref} holds full numbers")
    if held and a.eye:
        stop("a model that can see is tested from its full weights only")
    os.makedirs(os.path.join(a.dir, "cache"), exist_ok=True)
    told = {"also": also, **({"squeezed": True} if held else {}), "texts": sorted({*TEXTS, *a.texts, *([PICTURES] if a.eye else [])}), **({"eye": os.path.abspath(a.eye), "eye_imatrix": a.eye_imatrix and os.path.abspath(a.eye_imatrix)} if a.eye else {})}
    json.dump(told, open(os.path.join(a.dir, "sweep.json"), "w"))
    T, tests, full, _ = layout_of(a)
    # in a mixed order, always the same: the first tests then stand for all of them, and the "min left" can be believed early
    lines, E = [f"{k}\t{tests[k][0]}\t@{tests[k][1]}\n" for k in sorted(tests, key=lambda k: hashlib.sha256(k.encode()).digest())], eye_of(a.dir)
    # the picture reader does nothing while only words are read: its tests are read on pictures, and cost nothing on the other texts
    for name, L in ("arms.tsv", lines), ("text-arms.tsv", [l for l in lines if l.split("\t")[1] not in E]):
        with open(os.path.join(a.dir, name), "w", encoding="utf-8") as f:
            f.writelines(L)
    say(f"part sweep: {len(T)} tensors, {len(T) - len(full)} to squeeze, each alone at every size that fits it: {len(tests)} tests")


# --- what was measured --------------------------------------------------------------------------------------------------


def read_scores(path):
    """{arm: {text: (KLD, margin)}}"""
    out = defaultdict(dict)
    for l in open(path, encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 4:
            out[f[0]][f[1]] = (float(f[2]), float(f[3]))
    return out


def mend(path):
    """a reader that is killed can leave half a line, or a score without its pieces. Before the next one adds to the files, only the tests that are whole in both
    stay; the others are read again. part_sweep.cpp does the same. Returns {(arm, text)} of what is there"""
    rows = []
    for p, fields in ((path, 7), (path + ".pieces", 4)):
        lines = open(p, encoding="utf-8", newline="").read().split("\n")[:-1] if os.path.exists(p) else []   # what follows the last line end is half a line
        rows.append({tuple(f[:2]): l for l in lines if len(f := l.split("\t")) == fields})
    both = [k for k in rows[0] if k in rows[1]]
    for p, r in zip((path, path + ".pieces"), rows):
        now = "".join(r[k] + "\n" for k in both)
        if os.path.exists(p) and open(p, encoding="utf-8", newline="").read() != now:
            with open(p + ".part", "w", encoding="utf-8", newline="") as f:
                f.write(now)
            os.replace(p + ".part", p)
    return set(both)


def above(score, noise):
    """{text: KLD over what reading the unchanged model in other batches gives}. Noise never counts as nothing"""
    return {t: max(k - noise.get(t, (0, 0))[0], 0.05 * noise.get(t, (0, 0))[0], 0.0) for t, (k, _) in score.items()}


def weights(tests, S):
    """{text: weight}, mean 1 over the sweep's error: every text counts the same in a price. A plan has to win on each of them, and on some models
    one text's errors are ten times the other's and would decide alone (Hy4.1: wiki against code)"""
    sums = defaultdict(float)
    for k in tests:
        for t, v in above(S[k], S.get("(again)", {})).items():
            sums[t] += v
    mean = sum(sums.values()) / len(sums)
    return {t: mean / v if v > 0 else 1.0 for t, v in sums.items()}


def cost(score, noise, W):
    """one number an arm: the texts' mean, each text by its weight"""
    v = above(score, noise)
    return sum(x * W[t] for t, x in v.items()) / len(v)


def read_err(paths):
    out = defaultdict(dict)
    for p in paths:
        for l in open(p, encoding="utf-8"):
            f = l.rstrip("\r\n").split("\t")
            if len(f) >= 4 and l[0] != "#":
                out[f[0]][f[1].upper()] = float(f[3])
    return out


def wanted(a):
    """the texts that every test must be read on: all of TEXTS always, and what else the sweep was asked for (your own prompts). Never worked out
    from the scores: a text that is missing from all of them would then not be missed"""
    return {*TEXTS, *asked(a.dir).get("texts", ()), *([PICTURES] if asked(a.dir).get("eye") else [])}


def sighted(a, tests, S):
    """the scores with 0 where a part of the picture reader has none on a text without pictures: it is not even loaded for those"""
    if E := eye_of(a.dir):
        for k, (n, _) in tests.items():
            if n in E and PICTURES in S.get(k, {}):
                for t in wanted(a) - {PICTURES}:
                    S[k].setdefault(t, (0.0, 0.0))
    return S


def counted(T, tests, full, less, S, texts, unread=()):
    """what was really tested, against what the model needs. -> (lines to paste, [missing tests], {tensor kept at full size: reason})"""
    full = {**full, **{n: "the engine does not load it to read text, so it can't be tested" for n in unread if n in T}}
    need = {k: v for k, v in tests.items() if v[0] not in full}
    right = lambda k, t: t in S.get(k, {}) and math.isfinite(S[k][t][0])
    good = lambda k: all(right(k, t) for t in texts)
    gone, by = [k for k in need if not good(k)], defaultdict(list)
    for k in gone:
        by[need[k][0]].append(need[k][1])
    parts, whole, why = {n for n, _ in need.values()}, sum(w * r for w, r, _, _ in T.values()), defaultdict(list)
    for n, y in full.items():
        why[y].append(n)
    out = ["PARTS CHECK, from the files", f"In the model's own list: {len(T):,} tensors"]
    out += [f"Kept at full size: {len(ns):,}, {sum(T[n][0] * T[n][1] for n in ns) / whole:.2%} of the weights ({y})" for y, ns in sorted(why.items())]
    out += [f"Fewer sizes possible: {len(less):,} ({next(iter(less.values()))})"] if less else []
    out += [f"To test: {len(parts):,} parts, each alone at every size = {len(need):,} tests, each on {' and '.join(sorted(texts))}",
            f"Tested at every size: {len(parts) - len(by):,} of {len(parts):,} parts ({len(need) - len(gone):,} of {len(need):,} tests)"]
    if none := [t for t in sorted(texts) if need and not any(right(k, t) for k in need)]:
        out.append(f"MISSING TEXT: no scores at all on {' and '.join(none)}")
    if gone:
        show = [f"{n} ({' '.join(t)})" for n, t in sorted(by.items())]
        out.append(f"MISSING: {len(gone):,} tests in {len(by):,} parts: " + "; ".join(show[:10]) + (f"; and {len(show) - 10} more parts" if len(show) > 10 else ""))
    return out, gone, full


def finer(T, tests, S):
    """the scores of a sweep from a squeezed start, put right in two ways. -> (scores, how many tests of sizes that it can't show)

    Where a size rounds as finely as the start's own or finer, next to nothing changes, and that is not what the size costs from full weights. And engines round
    what they multiply a squeezed weight with to 8 bits: any change at all makes that fall differently in every layer behind it, on Granite 1B 0.006 a test, more
    than most parts cost at 4 bits. The part's own score at its finest size is that and nothing else, so it comes off the others."""
    out, noise, many, by = defaultdict(dict, S), S.get("(again)", {}), 0, defaultdict(dict)
    for k, (n, t) in tests.items():
        by[n][t] = k
    for n, L in by.items():
        if (own := T[n][3]) in FULL:
            continue
        if lost := [t for t in (own, *L) if t not in ROUGH]:
            stop(f"{n}: nothing is known about how finely {lost[0]} rounds, which a squeezed start needs")
        seen = [t for t in L if ROUGH[t] > 1.02 * ROUGH[own]]
        if not seen:
            stop(f"{n} holds {own} in the start, and no size is coarser: start from a finer file")
        last, best = min(seen, key=ROUGH.get), min(L, key=ROUGH.get)
        floor = S[L[best]] if best not in seen else noise
        for t in L:
            of = t if t in seen else last
            out[L[t]] = {x: (noise.get(x, (0, 0))[0] + v * ROUGH[t] / ROUGH[of], S[L[t]][x][1]) for x, v in above(S[L[of]], floor).items()}
            many += t not in seen
    return out, many


def believed(a, tests, S):
    """the scores, put right if the sweep's start was squeezed. -> (scores, how many)"""
    return finer(tensors(a.ref), tests, S) if asked(a.dir).get("squeezed") else (S, 0)


def complete(a):
    """count, or stop -> (T, {test: (tensor, TYPE)}, {tensor kept: reason}, scores)"""
    T, tests, full, less = layout_of(a)
    path = os.path.join(a.dir, "sweep.tsv")
    S = sighted(a, tests, read_scores(path) if os.path.exists(path) else {})
    unread = [l.strip() for l in open(path + ".missing", encoding="utf-8")] if os.path.exists(path + ".missing") else []
    out, gone, full = counted(T, tests, full, less, S, wanted(a), unread)
    say("\n".join(out))
    if gone or not tests:
        stop("Nothing may be planned or rounded until every part was tested at every size")
    say("RESULT: every part was tested alone at every size")
    tests = {k: v for k, v in tests.items() if v[0] not in full}
    S, many = believed(a, tests, S)
    if asked(a.dir).get("squeezed"):
        say(f"The start is squeezed: {many:,} of these tests are of sizes as fine as its own or finer. It can't show what those cost, so their prices are worked out from the last coarser size")
        T = {n: (w, r, d, "BF16" if n in full and ty not in FULL and ty in BLOCK else ty) for n, (w, r, d, ty) in T.items()}   # what isn't planned stays full in the finished file
    return T, tests, full, S


def cmd_count(a):
    complete(a)


def prices(tests, S):
    """{tensor: {TYPE: price}}: each test's own score and nothing else"""
    noise, P, W = S.get("(again)", {}), defaultdict(dict), weights(tests, S)
    for k, (n, t) in tests.items():
        P[n][t] = cost(S[k], noise, W)
    return P


EYE = re.compile(r"(v|mm|a|resampler|adapter)\.")  # how llama.cpp names what comes before the model's own first layer in a picture reader


def front(names):
    """the first half of the model's matrices, by layer. A picture reader stands before all of them"""
    eye = {n for n in names if EYE.match(n)}
    names = sorted((n for n in names if n not in eye), key=lambda n: int(m[1]) if (m := LAY.match(n)) else -1)
    return set(names[: len(names) // 2]) | eye


def righted(P, halves):
    """the prices with each half of the layers by its own factor"""
    first = front(P)
    return {n: {t: v * halves[n not in first] for t, v in o.items()} for n, o in P.items()}


def table_of(T, tests, full, S, halves=None):
    """the price table's lines. What is kept at full size is in the budget, not in the choice"""
    P, out = prices(tests, S), []
    P = righted(P, halves) if halves else P
    for n, (w, r, d, ty) in T.items():
        if n in full and not quant(ty):
            continue
        if n in full:
            out.append(f"{n}\t{ty}\t{nbytes(w, r, ty)}\t0\n")
        else:
            out += [f"{n}\t{t}\t{nbytes(w, r, t)}\t{v:.6g}\n" for t, v in sorted(P[n].items(), key=lambda x: bits(x[0]))]
    return out


def cmd_prices(a):
    T, tests, full, S = complete(a)
    with open(os.path.join(a.dir, "report.tsv"), "w", encoding="utf-8") as f:
        P = prices(tests, S)
        f.writelines(["# tensor\tweights\tadded error by type\tnote\n",
                      *("\t".join([n, str(w * r), " ".join(f"{t}:{v:.3g}" for t, v in sorted(P[n].items(), key=lambda x: bits(x[0]))) if n in P else "full size", full.get(n, "")]) + "\n" for n, (w, r, d, ty) in T.items())])
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(table_of(T, tests, full, S))
    if ag := S.get("(again)", {}):
        say("part sweep: reading the unchanged model in other batches: " + ", ".join(f"{t} {k:.2g}" for t, (k, _) in ag.items()))


def halved(a, tests):
    """the scores as the odd and the even pieces of the texts give them -> (S, S), or None"""
    p, out = os.path.join(a.dir, "sweep.tsv.pieces"), (defaultdict(dict), defaultdict(dict))
    if not os.path.exists(p):
        return None
    for l in open(p, encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        v = [float(x) for x in f[2].split()]
        if len(v) < 2:
            return None
        for i in (0, 1):
            out[i][f[0]][f[1]] = (sum(v[i::2]) * len(v) / len(v[i::2]), 0.0)
    out = tuple(sighted(a, tests, x) for x in out)
    return tuple(believed(a, tests, x)[0] for x in out) if all(set(x.get(k, ())) >= wanted(a) for k in tests for x in out) else None


# --- do they add up? ----------------------------------------------------------------------------------------------------


def mixes(items):
    return {n: read_lines(p) for n, p in (x.split("=", 1) for x in items)}


def cmd_mixes(a):
    T = all_tensors(a.ref, a.dir)
    with open(os.path.join(a.dir, a.arms), "w", encoding="utf-8") as f:
        for n, L in mixes(a.mix).items():
            if lost := [t for t in L if t not in T]:
                stop(f"{n}: {len(lost)} weights are not in the model, e.g. {lost[0]}")
            f.writelines(f"{n}\t{t}\t@{ty}\n" for t, ty in L.items() if ty not in ("F32", "BF16", "F16"))


def cmd_rivals(a):
    """the layouts of the files that a plan has to beat, to be read as whole models like the plans. Rounded by us, so near to those files and not the same: they
    only show the planner where it has to do better, and the files themselves are the judge (plan_gate.py)"""
    T, tests, _, _ = layout_of(a)
    known = {(n, t) for n, t in tests.values()}
    with open(os.path.join(a.dir, "rivals.tsv"), "w", encoding="utf-8") as f:
        for r in a.rival:
            L = {n: t for x in r[1:] for n, (_, _, _, t) in tensors(x).items() if n in T and t not in ("F32", "F16", "BF16") and quant(t)}
            if odd := [f"{n} at {t}" for n, t in L.items() if (n, t) not in known]:
                say(f"part sweep: {r[0]} can't be read as a layout: {odd[0]} is not among the tests")
                continue
            f.writelines(f"{r[0]}\t{n}\t@{t}\n" for n, t in L.items())


def foretold(P, L):
    s = 0.0
    for n, t in L.items():
        if t in ("F32", "F16", "BF16"):
            continue
        if t not in P.get(n, {}):
            stop(f"{n} was never tested at {t}, and the plan squeezes it to that")
        s += P[n][t]
    return s


def judge(pred, real, off, apart=1.25):
    """-> (rows, [why not]). One common factor is allowed: a plan needs the order and the relative sizes, not the scale. But not a small one: an
    error that any change starts, once a file, and that sits in every part's score makes the sum far too big and all parts look alike"""
    f = math.exp(sum(math.log(real[n] / pred[n]) for n in pred) / len(pred))
    rows = [(n, pred[n] * f, real[n], real[n] / (pred[n] * f)) for n in sorted(pred, key=real.get)]
    why = [f"{n} was foretold {p:.4f} and measured {r:.4f}" for n, p, r, x in rows if not 1 / off <= x <= off]
    if f < TWICE:
        why.append(f"whole plans measure only {f:.2f} times the sum of their parts: the same error was counted again in every part")
    for i, x in enumerate(rows):
        why += [f"{x[0]} measured closer than {y[0]}, the prices say the other way round" for y in rows[i + 1 :] if y[2] > apart * x[2] and y[1] < x[1]]
    return rows, why, f


def cmd_check(a):
    P, W = own_prices(a)[1], a.weights
    S = read_scores(os.path.join(a.dir, "mixes-scores.tsv"))
    noise = S.get("(again)", {})
    L = mixes(a.mix)
    if len(set(L) - {START}) < 3:
        sys.exit("part_sweep: check wants three plans or more")
    if START not in L and any("_exps." in n for n in P):
        sys.exit(f"part_sweep: a model with experts also needs the mix `{START}`, every part at its biggest size")
    texts = sorted(W)
    real = {n: cost(S[n], noise, W) for n in L if n in S and set(S[n]) >= set(W)}
    if set(real) != set(L):
        sys.exit(f"part_sweep: no score for {sorted(set(L) - set(real))}")
    # the two halves of the layers, on every text by itself: the factor each half's prices need for `front` and `back` to come out as measured
    tilt, by, why0 = 1.0, by_text(a, P), []
    if {"front", "back"} <= set(L):
        for t in texts:
            x = {n: above(S[n], noise)[t] - (max(0.0, above(S[START], noise)[t] - foretold(by[t], L[START])) if START in L else 0) for n in ("front", "back")}
            if not (fit := level(by[t], L, x)):
                why0.append(f"on {t}, no price of the first layers and the last explains what whole plans measure")
                continue
            g = fit[0] / fit[1]
            say(f"part sweep: {t}: the first half of the layers is priced {max(g, 1 / g):.2f} times too {'low' if g > 1 else 'high'} against the last")
            tilt = max(tilt, g, 1 / g)
    pred, once = {n: foretold(P, x) for n, x in L.items()}, 0.0
    if START in pred:  # what a file with free expert picks costs before any part is squeezed hard: once a file, so it is in no price
        once = max(0.0, real.pop(START) - pred.pop(START))
        say(f"part sweep: expert picks that flip cost {once:.5f}, once a file")
        if low := [n for n in real if real[n] <= once]:
            stop(f"{low[0]} measured {real[low[0]]:.5f}, no more than the picks alone")
        real = {n: v - once for n, v in real.items()}
    rows, why, f = judge(pred, real, OFF)
    say(f"part sweep: summed prices against real mixed plans (common factor {f:.2f})")
    for n, p, r, x in rows:
        say(f"  {n}: foretold {p:.5f}, measured {r:.5f}, {x:.2f} times")
    tables, factors, halves, second, doubts = [sha(a.prices)], [f], None, a.prices + ".righted", []
    if os.path.exists(second):
        os.remove(second)
    why += why0
    if why0:
        pass
    elif tilt > TILT:
        why.append(f"the two halves of the layers are priced {tilt:.2f} times apart, and more than {TILT:g} can't be put right")
    elif tilt > OFF or (why and tilt > 1.0):
        halves = level(P, L, real)
        new = {n: foretold(righted(P, halves), L[n]) for n in real} if halves else None
        rows, why2, f2 = judge(new, real, OFF) if new else ([], ["the halves could not be put right"], f)
        say(f"part sweep: with the first half times {halves[0]:.2f} and the last times {halves[1]:.2f}:" if halves else "part sweep: no factors fit")
        for n, p, r, x in rows:
            say(f"  {n}: foretold {p:.5f}, measured {r:.5f}, {x:.2f} times")
        why = why2
        if not why or a.small and halves:
            T, tests, full, S1 = complete(a)
            with open(second, "w", encoding="utf-8") as o:
                o.writelines(table_of(T, tests, full, S1, halves))
            tables.append(sha(second)), factors.append(f2)
            say(f"part sweep: two plans will be made, from both tables, and the whole model decides ({os.path.basename(second)})")
    if a.small and why:
        # the mixes are up to 30% smaller than the file that is wanted, and under 3 bits those are close to broken. What counts there is the plan's own whole model
        why, doubts = [], why
        say("part sweep: at this size errors work on each other, and the parts don't add up:", *["\n  " + w for w in doubts], "\nSo a plan is only taken if its whole model is closer than every file that it has to beat")
    json.dump({"factors": factors, "rows": rows, "why": why, "doubts": doubts, "once": once, "prices": tables, "halves": halves, "tilt": tilt, "far": max(foretold(P, x) for x in L.values())}, open(os.path.join(a.dir, "check.json"), "w"), indent=1)
    if why:
        stop("The parts don't add up to what real plans score, so no plan from these prices:", *["\n  " + w for w in why])
    if not doubts:
        say("part sweep: the parts add up")


def by_text(a, P):
    """{text: {tensor: {TYPE: price}}}: what each text says by itself"""
    S = read_scores(os.path.join(a.dir, "sweep.tsv"))
    S = sighted(a, tests := {f"one|{n}|{k}": (n, k) for n, o in P.items() for k in o}, S)
    S, _ = believed(a, tests, S)
    noise = S.get("(again)", {})
    out = {t: {n: {k: above(S[f"one|{n}|{k}"], noise)[t] for k in o} for n, o in P.items()} for t in a.weights}
    return {t: righted(x, a.halves) for t, x in out.items()} if a.halves else out


def level(P, L, real):
    """(factor of the first half, factor of the last) that make `front` and `back` come out as measured, or None"""
    first = front(P)
    part = lambda n, want: sum(P[m][t] for m, t in L[n].items() if (m in first) == want and m in P and t in P[m])
    a, b, c, d = part("front", True), part("front", False), part("back", True), part("back", False)
    det = a * d - b * c
    if not det:
        return None
    x, y = (real["front"] * d - b * real["back"]) / det, (a * real["back"] - c * real["front"]) / det
    return (x, y) if x > 0 and y > 0 else None


def rivals_cost(a):
    """{name: what the layout of each file to beat costs as a whole model, on the words the parts were tested on}"""
    p = os.path.join(a.dir, "rivals-scores.tsv")
    S = read_scores(p) if os.path.exists(p) else {}
    noise = S.pop("(again)", {})
    return {n: cost(s, noise, a.weights) for n, s in S.items() if set(s) == set(a.weights)}


def cmd_choose(a):
    """every plan as a whole model: all its matrices squeezed at once and read. The one that costs least there is taken, if it bears out its forecast"""
    L, S = mixes(a.mix), read_scores(os.path.join(a.dir, "plans-scores.tsv"))
    best, said, tables = None, [], a.prices
    for (n, x), a.prices in zip(L.items(), tables, strict=True):
        P, d = checked(a)[1], json.load(open(os.path.join(a.dir, "check.json"), encoding="utf-8"))
        noise = S.get("(again)", {})
        if n not in S or set(S[n]) != set(a.weights):
            sys.exit(f"part_sweep: no score for {n}")
        real, why = cost(S[n], noise, a.weights), []
        # one common factor, and what flipped expert picks cost once a file, were measured on the mixes
        for t, one in {"all texts": None, **by_text(a, P)}.items():
            m = real if one is None else above(S[n], noise)[t]
            p = foretold(P if one is None else one, x) * d["factors"][d["prices"].index(sha(a.prices))] + (d["once"] if one is None else 0)
            if one is None or not d["once"]:
                say(f"part sweep: {n}, {t}: foretold {p:.5f}, the whole model measures {m:.5f}, {m / p:.2f} times")
                if m > OFF * p and not d.get("doubts"):
                    why.append(f"{n} was foretold {p:.4f} on {t}, and its whole model measures {m:.4f}")
        if d.get("doubts"):   # its forecast is worth little, so the files it has to beat are the measure
            their = rivals_cost(a)
            why += [f"{n} measures {real:.4f} as a whole model, and {r} only {v:.4f}" for r, v in their.items() if v <= real]
            if not their:
                why.append(f"{n} can't be trusted by its forecast, and there is no file of its size to hold it against")
        said += why
        if not why and (best is None or real < best[1]):
            best = (n, real, a.prices)
    with open(os.path.join(a.dir, "chosen.json"), "w", encoding="utf-8") as f:
        json.dump({"plan": best and best[0], "prices": best and best[2], "why": said}, f)
    if not best:
        stop("The plan's whole model does not beat the files of its size:" if d.get("doubts") else "The plan's whole model does not bear out what its parts foretold:", *["\n  " + w for w in said])
    say(f"part sweep: {best[0]} is taken")


# --- a second round of tests, from inside the plan -------------------------------------------------------------------------


def read_pieces(path):
    """{arm: {text: [what each piece adds to the mean]}}"""
    out = defaultdict(dict)
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            f = l.rstrip("\n").split("\t")
            out[f[0]][f[1]] = [float(x) for x in f[2].split()]
    return out


def byte_price(P, L, size):
    """what a byte is worth in this plan: the price at which its choices come closest to being each part's best"""
    seen = []
    for n, o in P.items():
        for t, v in o.items():
            more = size[n, t] - size[n, L[n]]
            if more and (o[L[n]] - v) / more > 0:
                seen.append((o[L[n]] - v) / more)
    if not seen:
        return 0.0
    regret = lambda c: sum(o[L[n]] + c * size[n, L[n]] - min(v + c * size[n, t] for t, v in o.items()) for n, o in P.items())
    lo, hi = math.log(min(seen)), math.log(max(seen))
    grid = [math.exp(lo + (hi - lo) * i / 400) for i in range(401)]
    return min(grid, key=regret)


def in_doubt(P, L, size):
    """{tensor: [TYPE]}: the sizes to try again, up to STEPS up and down, for every part where one of them nearly won"""
    c, out = byte_price(P, L, size), {}
    for n, o in P.items():
        ladder = []   # by size, without those that a smaller one beats
        for t in sorted(o, key=lambda t: (size[n, t], o[t])):
            if t == L[n] or not ladder or o[t] < o[ladder[-1]]:
                ladder.append(t)
        k = ladder.index(L[n])
        steps = ladder[max(0, k - STEPS) : k] + ladder[k + 1 : k + 1 + STEPS]
        if any(o[t] + c * size[n, t] - o[L[n]] - c * size[n, L[n]] < NEARLY * max(o[t], o[L[n]]) for t in steps):
            out[n] = steps
    return out


def cmd_near(a):
    T, P, full, _ = checked(a)
    L = read_lines(a.lines)
    size = {(n, t): nbytes(T[n][0], T[n][1], t) for n, o in P.items() for t in o}
    again, whole = in_doubt(P, L, size), {n: t for n, t in L.items() if t not in ("F32", "BF16", "F16")}
    arms = [(ASIS, whole)][: len(again)] + [(f"near|{n}|{t}", {**whole, n: t}) for n, types in again.items() for t in types]
    arms = "".join(f"{k}\t{m}\t@{u}\n" for k, x in arms for m, u in x.items())
    to = os.path.join(a.dir, "near.tsv")
    if not os.path.exists(to) or open(to, encoding="utf-8").read() != arms:
        for f in ("near-scores.tsv", "near-scores.tsv.pieces"):   # those belong to another plan
            if os.path.exists(p := os.path.join(a.dir, f)):
                os.remove(p)
    with open(to, "w", encoding="utf-8") as f:
        f.write(arms)
    say(f"part sweep: a second round from inside {os.path.basename(a.lines)}: {len(again)} of {len(P)} parts, {sum(map(len, again.values()))} tests")


def spread(v):
    """the noise, squared, of a sum of pieces. v: {text: [what each piece adds]}"""
    s = 0.0
    for x in v.values():
        if (m := len(x)) > 1:
            mean = sum(x) / m
            s += m / (m - 1) * sum((y - mean) ** 2 for y in x)
    return s


def in_place(price, alone, inside):
    """the two rounds put together. alone, inside: {(tensor, TYPE): {text: [pieces]}}, what moving a part there from its size in the plan adds, in the full model
    and inside the plan. price: {(tensor, TYPE): the larger of the prices of the two sizes}. -> ({(tensor, TYPE): share}, scale, how far the rounds truly differ)

    `scale` is how much more or less any change costs inside the plan. It is the same for all parts, so it moves no choice. What the two rounds still differ by is
    partly noise, and the share says how much of it can be believed: near 0 where the pieces of the text don't agree on it. In gently squeezed plans that is
    everywhere, and the prices stay as they were. Half of what is believed goes into the price: each part was moved while all others stood still, and in the new
    plan many move at once."""
    keys = list(inside)
    x, y = ({k: sum(map(sum, d[k].values())) for k in keys} for d in (alone, inside))
    w = {k: 1 / (spread(inside[k]) + (0.3 * price[k]) ** 2) for k in keys}
    if (den := sum(w[k] * x[k] ** 2 for k in keys)) <= 0 or (scale := sum(w[k] * x[k] * y[k] for k in keys) / den) <= 0:
        return dict.fromkeys(keys, 0.0), 1.0, 0.0
    s = {k: spread({t: [b / scale - c for b, c in zip(inside[k][t], alone[k][t], strict=True)] for t in inside[k]}) for k in keys}
    r = {k: y[k] / scale - x[k] for k in keys}
    v = {k: 1 / (s[k] + (0.3 * price[k]) ** 2) ** 2 for k in keys}
    true = max(0.0, sum(v[k] * (r[k] ** 2 - s[k]) * price[k] ** 2 for k in keys) / sum(v[k] * price[k] ** 4 for k in keys))
    return {k: true * price[k] ** 2 / (true * price[k] ** 2 + s[k]) if true else 0.0 for k in keys}, scale, math.sqrt(true)


def second_round(a, P, B, lines, name):
    """P: {tensor: {TYPE: price}}, B: by_text(). -> both, with what the second round (near-scores.tsv) says about the plan `name` (lines) worked in"""
    one, two, plans = (read_pieces(os.path.join(a.dir, f + ".pieces")) for f in ("sweep.tsv", "near-scores.tsv", "plans-scores.tsv"))
    L, W, first = read_lines(lines), {t: w / len(a.weights) for t, w in a.weights.items()}, front(P)
    half = lambda n: a.halves[n not in first] if a.halves else 1.0
    tests = [tuple(k.split("|")[1:]) for k in two if k.startswith("near|")]
    if lost := [f"{n} at {t}" for n, t in tests if set(two[f"near|{n}|{t}"]) != set(W) or not {f"one|{n}|{t}", f"one|{n}|{L[n]}"} <= set(one)] or [ASIS] * (set(two[ASIS]) != set(W)):
        stop(f"the second round is not complete, or the first has no scores by piece: {lost[0]}")
    for t in W:   # the whole plan was read before, by llama.cpp. The second round may have had the other reader
        if abs((x := sum(two[ASIS][t])) - (y := sum(plans[name][t]))) > 0.1 * max(x, y):
            stop(f"the second round's reader makes {x:.6f} of the plan on {t}, and llama.cpp {y:.6f}")
    less = lambda u, v, f=1.0: {t: [f * W[t] * (p - q) for p, q in zip(u.get(t, ()), v.get(t, ()))] for t in W}   # a picture reader's part has no score where there is no picture
    alone = {(n, t): less(one[f"one|{n}|{t}"], one[f"one|{n}|{L[n]}"], half(n)) for n, t in tests}
    inside = {(n, t): less(two[f"near|{n}|{t}"], two[ASIS]) for n, t in tests}
    for k in tests:
        alone[k] = {t: v or [0.0] * len(inside[k][t]) for t, v in alone[k].items()}
    share, scale, true = in_place({(n, t): max(P[n][t], P[n][L[n]]) for n, t in tests}, alone, inside)
    P, B = {n: dict(o) for n, o in P.items()}, {x: {n: dict(o) for n, o in p.items()} for x, p in B.items()}
    for k in tests:
        n, t = k
        for x in W:
            add = HALF * share[k] * (sum(inside[k][x]) / scale - sum(alone[k][x]))
            P[n][t] += add
            B[x][n][t] += add / W[x]
    say(f"part sweep: second round: {len(tests)} tests, a change costs {scale:.2f} times as much inside the plan, and beyond that the two rounds differ by {true:.0%} of a part's price")
    return P, B


def cmd_agree(a):
    """some of the tests, done over by the other reader: llama.cpp's own arithmetic"""
    S, A = (read_scores(os.path.join(a.dir, f)) for f in ("sweep.tsv", "agree.tsv"))
    A.pop("(again)", None)
    bad = 0
    if short := sorted({t for v in A.values() for t in wanted(a) - {PICTURES} - set(v)}):   # pictures are read by llama.cpp's reader anyway
        stop(f"llama.cpp has not read every test on {' and '.join(short)}")
    for k, v in A.items():
        for t, (y, _) in v.items():
            x = S[k][t][0]
            ok = abs(x - y) <= max(0.1 * max(x, y), 1e-5)
            bad += not ok
            say(f"part sweep: {k} on {t}: {x:.6f}, and {y:.6f} in llama.cpp" + ("" if ok else "  APART"))
    if bad or not A:
        stop("the two readers don't agree")


def own_prices(a):
    """the table must be the one these scores give: worked out again, so an edited or older table is found. -> (T, {tensor: {TYPE: price}}, kept)"""
    T, tests, full, S = complete(a)
    p, a.weights = os.path.join(a.dir, "check.json"), weights(tests, S)
    halves = json.load(open(p, encoding="utf-8")).get("halves") if os.path.exists(p) else None
    have, a.halves = open(a.prices, encoding="utf-8").readlines() if os.path.exists(a.prices) else None, None
    if have == table_of(T, tests, full, S):
        return T, prices(tests, S), full
    if halves and have == table_of(T, tests, full, S, halves):
        a.halves = halves
        return T, righted(prices(tests, S), halves), full
    stop(f"{a.prices} is not what the tests in {a.dir} measured")


def checked(a):
    """right before a plan is made: every part tested at every size, these exact prices, held against real plans. -> own_prices() and check.json"""
    got, p = own_prices(a), os.path.join(a.dir, "check.json")
    d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    if not d:
        stop("No plan from these prices: they were never held against real plans (check)")
    if sha(a.prices) not in d["prices"]:
        stop("No plan from these prices: another table was held against real plans")
    if d["why"]:
        stop("No plan from these prices:", *["\n  " + w for w in d["why"]])
    return *got, d


def cmd_require(a):
    checked(a)
    say(f"part sweep: {os.path.basename(a.prices)} may be planned from")


def cover(a):
    """a plan's list against the model's own: every matrix that can be squeezed is named, at a size it was tested at, and nothing else is"""
    T, P, full, d = checked(a)
    L = read_lines(a.lines)
    if x := [n for n in L if n not in T]:
        stop(f"{a.lines} names {len(x)} weights the model doesn't have, e.g. {x[0]}")
    if x := [n for n, t in L.items() if n in full and t not in ("F32", "F16", "BF16")]:
        stop(f"{a.lines} squeezes {x[0]}, which was not tested: {full[x[0]]}")
    if x := [n for n in P if n not in L]:
        stop(f"{a.lines} leaves out {len(x)} matrices, which llama-quantize would then squeeze to whatever it likes: {', '.join(x[:6])}")
    if x := [n for n, y in full.items() if n not in L and T[n][2] >= 2 and not KEPT.search(n) and n.endswith("weight") and T[n][3] in ("F32", "F16", "BF16")]:
        stop(f"{a.lines} must name what stays at full size too, or llama-quantize squeezes it: {', '.join(x[:6])}")
    v = foretold(P, L)
    # damage adds up while there is little of it. Past that it multiplies (Qwen3 0.6B: sums held up to a KLD of 0.6, and were 1.7 times off at 1.8)
    if v > 1.25 * d["far"]:
        stop(f"{a.lines} is foretold {v:.4f}, and sums were only held against real plans up to {d['far']:.4f}: check a plan squeezed this hard first")
    say(f"part sweep: {os.path.basename(a.lines)} names every matrix at a size it was tested at; foretold {v:.4f}, inside what was checked (up to {d['far']:.4f})")


def cmd_cover(a):
    cover(a)


def build_windows(a):
    exe, work = os.path.abspath(a.out if a.out.lower().endswith(".exe") else a.out + ".exe"), os.path.abspath(a.out) + "-build"
    has = [x for x in glob.glob(os.path.join(a.bin, "*.dll")) if re.match(r"(ggml|libomp).*\.dll$", os.path.basename(x), re.I)]
    if not any(os.path.basename(x).lower() == "ggml-base.dll" for x in has):
        sys.exit(f"part_sweep: {a.bin} has no ggml-base.dll. --bin is the folder of a finished llama.cpp of the same version, with its .dll files")
    for cmd in (["cmake", "-S", os.path.join(HERE, "windows"), "-B", work, "-DLLAMA=" + os.path.abspath(a.llama).replace(os.sep, "/"), f"-DPICTURES={'ON' if a.pictures else 'OFF'}"],
                ["cmake", "--build", work, "--config", "Release", "--target", "part_sweep", "--parallel"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        except FileNotFoundError:
            sys.exit("part_sweep: building on Windows needs CMake and Microsoft's C++ tools (Visual Studio Build Tools, \"Desktop development with C++\")")
        if r.returncode:
            sys.exit("part_sweep: it did not build:\n" + (r.stdout + r.stderr)[-2500:])
    made = [x for x in glob.glob(os.path.join(work, "**", "part_sweep.exe"), recursive=True)]
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    shutil.copyfile(made[0], exe)
    for x in has:  # Windows looks for these beside the program
        to = os.path.join(os.path.dirname(exe), os.path.basename(x))
        if not os.path.exists(to):
            try:
                os.link(x, to)
            except OSError:
                shutil.copyfile(x, to)


def cmd_build(a):
    if sys.platform == "win32":
        return build_windows(a)
    inc = [f"-I{os.path.join(a.llama, d)}" for d in ("include", "ggml/include", "src", "common")]
    cmd = ["g++", "-O3", "-fno-trapping-math", "-std=c++17", *inc, os.path.join(HERE, "part_sweep.cpp"), "-o", a.out, "-L" + a.bin, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath," + os.path.abspath(a.bin)]
    if a.pictures:
        cmd += ["-DPICTURES", "-lmtmd", f"-I{os.path.join(a.llama, 'tools/mtmd')}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit("part_sweep: it did not build:\n" + r.stderr[-1500:])


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = {n: sub.add_parser(n) for n in ("build", "arms", "count", "prices", "mixes", "rivals", "check", "choose", "near", "agree", "require", "cover")}
    for n in P:
        if n != "build":
            P[n].add_argument("--ref", required=n != "agree")
            P[n].add_argument("--dir", required=True)
        if n not in ("build", "mixes", "agree"):
            P[n].add_argument("--imatrix", required=True)
        if n in ("check", "choose", "near", "require", "cover"):
            P[n].add_argument("--prices", required=True, nargs="+" if n == "choose" else None)
        if n in ("mixes", "check", "choose"):
            P[n].add_argument("--mix", action="append", required=True)
    for x in ("--llama", "--bin", "--out"):
        P["build"].add_argument(x, required=True)
    P["build"].add_argument("--pictures", action="store_true", help="for a model that can see: needs llama.cpp's libmtmd in --bin")
    P["arms"].add_argument("--config", required=True, help="the model's own config.json: it says whether the model can see")
    P["arms"].add_argument("--eye", help="its picture reader in 16 bits (convert_hf_to_gguf.py --mmproj)")
    P["arms"].add_argument("--eye-imatrix", help="importance data for it (part_sweep --eye-sums)")
    P["arms"].add_argument("--squeezed-start", action="store_true", help="--ref is a finished file, for a computer that the full weights don't fit in")
    P["arms"].add_argument("--also", default="", help="types to test besides the usual ones, e.g. NVFP4. None can be left out")
    P["arms"].add_argument("--texts", nargs="*", default=[], help="texts every test must be read on, besides wiki and code")
    P["prices"].add_argument("--out", required=True)
    P["check"].add_argument("--small", action="store_true", help="a file under 3 bits a weight: where the parts don't add up, a plan has to beat every file of its size as a whole model instead")
    P["mixes"].add_argument("--arms", default="mixes.tsv", help="the list to write, in SWEEP")
    P["rivals"].add_argument("--rival", action="append", nargs="+", required=True, metavar="X", help="a name, the finished file, and its picture reader")
    for n in ("near", "cover"):
        P[n].add_argument("--lines", required=True)
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
