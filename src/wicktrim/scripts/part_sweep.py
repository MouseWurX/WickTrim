#!/usr/bin/env python3
"""Squeeze every part of the model alone, at every size it can be written in, and measure what that does to its answers.

    part_sweep.py build  --llama LLAMA_CPP_SOURCE --bin BUILD/bin --out part_sweep
    part_sweep.py arms   --ref REF.gguf --imatrix IM.gguf --dir SWEEP [--also IQ1_M]
    part_sweep --ref REF.gguf --arms SWEEP/arms.tsv --out SWEEP/sweep.tsv --imatrix IM.gguf --cache SWEEP/cache --noise --text wiki=.. --text code=..
    part_sweep.py count  --ref REF.gguf --imatrix IM.gguf --dir SWEEP           what is tested and what is missing, from the files
    part_sweep.py prices --ref REF.gguf --imatrix IM.gguf --dir SWEEP --out prices.tsv
    part_sweep.py mixes  --dir SWEEP --ref REF.gguf --mix NAME=types.lines ...      then part_sweep again with SWEEP/mixes.tsv and mixes-scores.tsv
    part_sweep.py check  --ref REF.gguf --imatrix IM.gguf --dir SWEEP --prices prices.tsv --mix NAME=types.lines ...
    part_sweep.py require --ref REF.gguf --imatrix IM.gguf --dir SWEEP --prices prices.tsv        right before a plan is made
    part_sweep.py cover  --ref REF.gguf --imatrix IM.gguf --dir SWEEP --prices prices.tsv --lines types.lines

Prices that are only calculated have ranked layers wrongly twice: by up to 702 times on Glimmer, and by 100 to 300 times on Dory2, whose
eight files all came out 2 to 4 times worse than another maker's. So there is one sweep, and no shorter one:

 - Every matrix of every layer, the embeddings and the output layer are squeezed alone, at every size that fits their rows. A price is that
   test's own score. Nothing is calculated, scaled, shared out between layers or read off between two sizes.
 - A plan may only use sizes a matrix was tested at. One missing score, and there are no prices and no plan (exit 3).
 - What can't be squeezed is named with its reason and stays at full size: rows of numbers without a second dimension, matrices llama-quantize
   never touches, and matrices the engine does not load to read text (they can't be measured, so they are not squeezed).
 - `count` works the list out again from the model's own file, not from the sweep's. The other commands start with it.
 - Models with experts: a part is tested with the experts that the full model picked. Free picks flip at any change, which is one start-up
   error a file, not one a part. Whole plans pick for themselves, and `check` holds the sum of the parts against those.
 - `check` holds the summed prices against real mixed plans. Off by more than 1.5 times, after one common factor, or two plans in the wrong
   order, and the exit code is 3: no plan from these prices.
"""

import argparse, hashlib, json, math, os, re, subprocess, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
STOP = 3
TYPES = "IQ2_XXS IQ2_XS IQ2_S Q2_K IQ3_XXS IQ3_S Q3_K IQ4_XS Q4_K Q5_K Q6_K Q8_0"  
# weights and bytes of one block
BLOCK = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q4_0": (32, 18), "Q4_1": (32, 20), "IQ4_NL": (32, 18), "MXFP4": (32, 17), "Q2_0": (64, 18), "Q6_K": (256, 210), "Q5_K": (256, 176), "Q4_K": (256, 144), "Q3_K": (256, 110), "Q2_K": (256, 84), "IQ4_XS": (256, 136), "IQ3_S": (256, 110), "IQ3_XXS": (256, 98), "IQ2_S": (256, 82), "IQ2_XS": (256, 74), "IQ2_XXS": (256, 66), "IQ1_M": (256, 56), "IQ1_S": (256, 50),
}  # fmt: skip
SMALL_ROWS = "Q2_0 MXFP4 IQ4_NL Q4_0 Q5_0 Q8_0"  # for rows that no 256-wide type fits
NEEDS_IM = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS")  # llama-quantize refuses these without importance data
START = "start"  # the mix with every part at its biggest size. A model with experts needs it
TWICE = 0.5  # whole plans at under this share of the sum of their parts: something that is there once was counted in every part. Not a setting
OFF = 1.5  # how far the summed prices may be from real plans. Not a setting
# what llama-quantize leaves at full size whatever it is asked (src/llama-quant.cpp, tensor_allows_quantization)
KEPT = re.compile(r"_norm\.weight$|ffn_gate_inp\.weight$|ffn_gate_tid2eid|engram_gate\.weight$|altup|laurel|per_layer_model_proj|ssm_conv1d|shortconv\.conv|position_embd|token_types|conv2d_spatial|conv_dw|indexer\.k_proj")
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
    out = [t for t in types if quant(t) and w % quant(t)[0] == 0]
    return out if len([t for t in out if bits(t) < 8]) >= 2 else [t for t in SMALL_ROWS.split() if quant(t) and w % quant(t)[0] == 0]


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


def lay_out(T, types, have):
    """T: tensors(). have: tensors with importance data. -> ({test: (tensor, TYPE)}, {tensor that is never squeezed: reason}, {tensor: why some sizes can't be written})"""
    tests, full, less = {}, {}, {}
    for n, (w, r, d, ty) in T.items():
        if ty.startswith("I") and ty[1:].isdigit():
            full[n] = "whole numbers, not weights"
        elif ty not in ("F32", "F16", "BF16"):
            stop(f"{n} holds {ty}. The sweep wants the model in full numbers")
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


def layout_of(a):
    """the tests this model needs, worked out from its own file. sweep.json only says which sizes were added to the usual ones"""
    p = os.path.join(a.dir, "sweep.json")
    also = json.load(open(p, encoding="utf-8")).get("also", []) if os.path.exists(p) else []
    if not (have := important(a.imatrix)):
        stop(f"{a.imatrix} holds no importance data, and without it the smallest sizes can't be tested")
    T = tensors(a.ref)
    return T, *lay_out(T, list(dict.fromkeys(TYPES.split() + also)), have)


def cmd_arms(a):
    also = a.also.upper().split()
    if odd := [t for t in also if t not in BLOCK or bits(t) >= 16]:
        stop(f"--also: {odd[0]} is no size to squeeze to")
    os.makedirs(os.path.join(a.dir, "cache"), exist_ok=True)
    json.dump({"also": also}, open(os.path.join(a.dir, "sweep.json"), "w"))
    T, tests, full, _ = layout_of(a)
    # in a mixed order, always the same: the first tests then stand for all of them, and the "min left" can be believed early
    with open(os.path.join(a.dir, "arms.tsv"), "w", encoding="utf-8") as f:
        f.writelines(f"{k}\t{tests[k][0]}\t@{tests[k][1]}\n" for k in sorted(tests, key=lambda k: hashlib.sha256(k.encode()).digest()))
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


def counted(T, tests, full, less, S, unread=()):
    """what was really tested, against what the model needs. -> (lines to paste, [missing tests], {tensor kept at full size: reason})"""
    texts = {t for k in tests for t in S.get(k, {})}
    full = {**full, **{n: "the engine does not load it to read text, so it can't be tested" for n in unread if n in T}}
    need = {k: v for k, v in tests.items() if v[0] not in full}
    good = lambda k: bool(texts) and all(t in S.get(k, {}) and math.isfinite(S[k][t][0]) for t in texts)
    gone, by = [k for k in need if not good(k)], defaultdict(list)
    for k in gone:
        by[need[k][0]].append(need[k][1])
    parts, whole, why = {n for n, _ in need.values()}, sum(w * r for w, r, _, _ in T.values()), defaultdict(list)
    for n, y in full.items():
        why[y].append(n)
    out = ["PARTS CHECK, from the files", f"In the model's own list: {len(T):,} tensors"]
    out += [f"Kept at full size: {len(ns):,}, {sum(T[n][0] * T[n][1] for n in ns) / whole:.2%} of the weights ({y})" for y, ns in sorted(why.items())]
    out += [f"Fewer sizes possible: {len(less):,} ({next(iter(less.values()))})"] if less else []
    out += [f"To test: {len(parts):,} parts, each alone at every size = {len(need):,} tests, on {', '.join(sorted(texts)) or 'no text'}",
            f"Tested at every size: {len(parts) - len(by):,} of {len(parts):,} parts ({len(need) - len(gone):,} of {len(need):,} tests)"]
    if gone:
        show = [f"{n} ({' '.join(t)})" for n, t in sorted(by.items())]
        out.append(f"MISSING: {len(gone):,} tests in {len(by):,} parts: " + "; ".join(show[:10]) + (f"; and {len(show) - 10} more parts" if len(show) > 10 else ""))
    return out, gone, full


def complete(a):
    """count, or stop -> (T, {test: (tensor, TYPE)}, {tensor kept: reason}, scores)"""
    T, tests, full, less = layout_of(a)
    path = os.path.join(a.dir, "sweep.tsv")
    S = read_scores(path) if os.path.exists(path) else {}
    unread = [l.strip() for l in open(path + ".missing", encoding="utf-8")] if os.path.exists(path + ".missing") else []
    out, gone, full = counted(T, tests, full, less, S, unread)
    say("\n".join(out))
    if gone or not tests:
        stop("Nothing may be planned or rounded until every part was tested at every size")
    say("RESULT: every part was tested alone at every size")
    return T, {k: v for k, v in tests.items() if v[0] not in full}, full, S


def cmd_count(a):
    complete(a)


def prices(tests, S):
    """{tensor: {TYPE: price}}: each test's own score and nothing else"""
    noise, P, W = S.get("(again)", {}), defaultdict(dict), weights(tests, S)
    for k, (n, t) in tests.items():
        P[n][t] = cost(S[k], noise, W)
    return P


def table_of(T, tests, full, S):
    """the price table's lines. What is kept at full size is in the budget, not in the choice"""
    P, out = prices(tests, S), []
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


# --- do they add up? ----------------------------------------------------------------------------------------------------


def mixes(items):
    return {n: read_lines(p) for n, p in (x.split("=", 1) for x in items)}


def cmd_mixes(a):
    T = tensors(a.ref)
    with open(os.path.join(a.dir, "mixes.tsv"), "w", encoding="utf-8") as f:
        for n, L in mixes(a.mix).items():
            if lost := [t for t in L if t not in T]:
                stop(f"{n}: {len(lost)} weights are not in the model, e.g. {lost[0]}")
            f.writelines(f"{n}\t{t}\t@{ty}\n" for t, ty in L.items() if ty not in ("F32", "BF16", "F16"))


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
    real = {n: cost(S[n], noise, W) for n in L if n in S}
    if set(real) != set(L):
        sys.exit(f"part_sweep: no score for {sorted(set(L) - set(real))}")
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
    json.dump({"factor": f, "rows": rows, "why": why, "once": once, "prices": sha(a.prices), "far": max(pred.values())}, open(os.path.join(a.dir, "check.json"), "w"), indent=1)
    if why:
        stop("The parts don't add up to what real plans score, so no plan from these prices:", *["\n  " + w for w in why])
    say("part sweep: the parts add up")


def own_prices(a):
    """the table must be the one these scores give: worked out again, so an edited or older table is found. -> (T, {tensor: {TYPE: price}}, kept)"""
    T, tests, full, S = complete(a)
    if not os.path.exists(a.prices) or open(a.prices, encoding="utf-8").readlines() != table_of(T, tests, full, S):
        stop(f"{a.prices} is not what the tests in {a.dir} measured")
    a.weights = weights(tests, S)
    return T, prices(tests, S), full


def checked(a):
    """right before a plan is made: every part tested at every size, these exact prices, held against real plans. -> own_prices() and check.json"""
    got, p = own_prices(a), os.path.join(a.dir, "check.json")
    d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    if not d:
        stop("No plan from these prices: they were never held against real plans (check)")
    if d["prices"] != sha(a.prices):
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


def cmd_build(a):
    inc = [f"-I{os.path.join(a.llama, d)}" for d in ("include", "ggml/include", "src", "common")]
    cmd = ["g++", "-O3", "-std=c++17", *inc, os.path.join(HERE, "part_sweep.cpp"), "-o", a.out, "-L" + a.bin, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath," + os.path.abspath(a.bin)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit("part_sweep: it did not build:\n" + r.stderr[-1500:])


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = {n: sub.add_parser(n) for n in ("build", "arms", "count", "prices", "mixes", "check", "require", "cover")}
    for n in P:
        if n != "build":
            P[n].add_argument("--ref", required=True)
            P[n].add_argument("--dir", required=True)
        if n not in ("build", "mixes"):
            P[n].add_argument("--imatrix", required=True)
        if n in ("check", "require", "cover"):
            P[n].add_argument("--prices", required=True)
        if n in ("mixes", "check"):
            P[n].add_argument("--mix", action="append", required=True)
    for x in ("--llama", "--bin", "--out"):
        P["build"].add_argument(x, required=True)
    P["arms"].add_argument("--also", default="", help="sizes to test besides the usual twelve, e.g. IQ1_M. None can be left out")
    P["prices"].add_argument("--out", required=True)
    P["cover"].add_argument("--lines", required=True)
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
