#!/usr/bin/env python3
"""Break the model into parts, squeeze each part at each bit width, and measure what that does to its answers.

    part_sweep.py build  --llama LLAMA_CPP_SOURCE --bin BUILD/bin --out part_sweep
    part_sweep.py arms   --ref REF.gguf [--imatrix IM.gguf] --dir SWEEP [--cut 14,38] [--types ...] [--once]
    part_sweep --ref REF.gguf --arms SWEEP/arms.tsv --out SWEEP/sweep.tsv --imatrix IM.gguf --cache SWEEP/cache --noise --text wiki=.. --text code=..
    part_sweep.py prices --ref REF.gguf --dir SWEEP [--calc prices.tsv ...] --out prices.tsv
    part_sweep.py mixes  --dir SWEEP --ref REF.gguf --mix NAME=types.lines ...      then part_sweep again with SWEEP/mixes.tsv and mixes-scores.tsv
    part_sweep.py check  --ref REF.gguf --dir SWEEP --prices prices.tsv --mix NAME=types.lines ...
    part_sweep.py require --ref REF.gguf --dir SWEEP --prices prices.tsv        right before a plan is made
    part_sweep.py cover  --ref REF.gguf --dir SWEEP --lines types.lines

Prices that are only calculated have ranked layers wrongly twice: by up to 702 times on Glimmer, and by 100 to 300 times on Dory2, whose
eight files all came out 2 to 4 times worse than another maker's. So nothing is priced here that was not measured:

 - Every tensor of the file is in the sweep: embeddings, output, norms, biases, routers, small attention and state pieces, every layer.
   One that can't be measured, or can't be written smaller, is in SWEEP/report.tsv with the reason. A tensor with neither a measurement nor
   a reason stops the run (exit 3).
 - Every kind of matrix, in the front, middle and back of the model, is squeezed alone at every width that fits its rows.
 - Every layer is squeezed alone too, attention and feed-forward apart, at about 2, 3 and 4 bits. That finds the layers that matter.
   With --once every matrix is squeezed alone instead, at about 3 bits, for 15 to 25% more time; with --each, alone at every width, for 4 to 8 times as much.
 - A matrix's price is its share of both measurements: the kinds' add up to what the kind cost, the layers' to what the layer cost. The
   calculated prices of plain_drift.py (--calc) may only split a measured cost between matrices, never set its size.
 - `check` holds the summed prices against real mixed plans. Off by more than --off (1.5 times, after one common factor), or two plans in the
   wrong order, and the exit code is 3: no plan from these prices.
"""

import argparse, hashlib, json, math, os, re, subprocess, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
STOP = 3
TYPES = "IQ2_XXS IQ2_XS IQ2_S Q2_K IQ3_XXS IQ3_S Q3_K IQ4_XS Q4_K Q5_K Q6_K Q8_0"  # --types all
# weights and bytes of one block
BLOCK = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q4_0": (32, 18), "Q4_1": (32, 20), "IQ4_NL": (32, 18), "MXFP4": (32, 17), "Q2_0": (64, 18), "Q6_K": (256, 210), "Q5_K": (256, 176), "Q4_K": (256, 144), "Q3_K": (256, 110), "Q2_K": (256, 84), "IQ4_XS": (256, 136), "IQ3_S": (256, 110), "IQ3_XXS": (256, 98), "IQ2_S": (256, 82), "IQ2_XS": (256, 74), "IQ2_XXS": (256, 66), "IQ1_M": (256, 56), "IQ1_S": (256, 50),
}  # fmt: skip
SPACED = "IQ2_XXS IQ2_S Q2_K IQ3_XXS Q3_K IQ4_XS Q5_K Q6_K"  # --types spaced: the four left out lie between two measured ones
SMALL_ROWS = "Q2_0 MXFP4 IQ4_NL Q4_0 Q5_0 Q8_0"  # for rows that no 256-wide type fits
NEEDS_IM = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS")  # llama-quantize refuses these without importance data
LAYER_BITS = (2.06, 3.06, 4.25)
SMALL_HALF = 0.01  # a layer half (all layers together) under this share of the weights gets one test a layer, not three
TINY = 0.0002  # a kind under this share of the weights is measured over the whole model, at its two end widths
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


def half(kind):
    k = kind.split(".")[0]
    return "experts" if "_exps" in k else k.split("_")[0]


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


def lay_out(T, types, have, cuts=(), each=False, once=False):
    """each: every matrix of every layer alone at every width, instead of kinds by thirds and layers by halves. once: kinds by thirds, and every matrix alone at one width instead of layers by halves. T: tensors(). -> (arms [(name, [(tensor, TYPE)])], notes {tensor: reason}). have: tensors with importance data"""
    layers = sorted({int(m[1]) for m in map(LAY.match, T) if m})
    whole = sum(w * r for w, r, d, _ in T.values())
    cuts = list(cuts) or ([layers[len(layers) // 3], layers[2 * len(layers) // 3]] if len(layers) >= 6 else [])
    zone = lambda l: sum(l >= c for c in cuts)
    arms, notes = [], {}
    can = {}
    for n, (w, r, d, ty) in T.items():
        if ty not in ("F32", "F16", "BF16"):
            notes[n] = f"holds {ty}, not weights in full numbers"
        elif d < 2:
            can[n] = ["BF16"]
            notes[n] = "one row of numbers: llama.cpp keeps these at 32 bits, so only 16 bits is tried, with its kind"
        else:
            can[n] = [t for t in fits(w, types) if t not in NEEDS_IM or n in have]
            if not can[n]:
                can[n] = ["BF16"]
                notes[n] = f"rows of {w} fit no smaller type"
            elif left := [t for t in fits(w, types) if t not in can[n]]:
                notes[n] = f"{', '.join(left)} not tried: llama-quantize refuses them without importance data, and there is none for it"
            if KEPT.search(n):
                notes[n] = (notes[n] + "; " if n in notes else "") + "measured, but llama-quantize always keeps it at full size"
    kinds = defaultdict(list)
    for n in can:
        m = LAY.match(n)
        kinds[(m[2] if m else n)].append(n)
    for k, ns in sorted(kinds.items()):
        big = sum(T[n][0] * T[n][1] for n in ns) >= TINY * whole and T[ns[0]][2] >= 2
        if each and T[ns[0]][2] >= 2:
            arms += [(f"one|{n}|{t}", [(n, t)]) for n in ns for t in sorted(can[n], key=bits)]
            continue
        groups = defaultdict(list)
        for n in ns:
            m = LAY.match(n)
            groups[f"kind|{'all' if not big or not m else zone(int(m[1]))}|{k}"].append(n)
        for g, mine in sorted(groups.items()):
            ts = [t for t in dict.fromkeys(t for n in mine for t in can[n]) if all(t in can[n] for n in mine)]
            if not ts:
                stop(f"the matrices of {g} share no type")
            ts.sort(key=bits)
            if not big and len(ts) > 2:
                ts = [ts[0], ts[-1]]
                for n in mine:
                    notes[n] = (notes[n] + "; " if n in notes else "") + f"under {TINY:.2%} of the weights: measured with its kind over the whole model, at two widths"
            arms += [(f"{g}|{t}", [(n, t) for n in mine]) for t in ts]
    # every matrix alone, once: how its kind's cost is shared out among the layers
    for n in can if once and not each else ():
        if LAY.match(n) and T[n][2] >= 2 and len(can[n]) > 1:
            t = min(can[n], key=lambda t: abs(bits(t) - LAYER_BITS[1]))
            arms.append((f"one|{n}|{t}", [(n, t)]))
    # every layer, half by half. Only halves that weigh something: the small kinds are in the sweep above
    cells = defaultdict(list)
    for n in can if not (each or once) else ():
        m = LAY.match(n)
        if m and T[n][2] >= 2 and sum(T[x][0] * T[x][1] for x in kinds[m[2]]) >= TINY * whole and len(can[n]) > 1:
            cells[int(m[1]), half(m[2])].append(n)
    weigh = defaultdict(int)
    for (l, h), ns in cells.items():
        weigh[h] += sum(T[n][0] * T[n][1] for n in ns)
    for (l, h), ns in sorted(cells.items()):
        ts = [t for t in can[ns[0]] if all(t in can[n] for n in ns)]
        at = LAYER_BITS if weigh[h] >= SMALL_HALF * sum(weigh.values()) else LAYER_BITS[1:2]
        for t in sorted({min(ts, key=lambda t: abs(bits(t) - b)) for b in at}, key=bits) if ts else ():
            arms.append((f"layer|{l}|{h}|{t}", [(n, t) for n in ns]))
    return arms, notes, cuts


def cmd_arms(a):
    T = tensors(a.ref)
    arms, notes, cuts = lay_out(T, {"all": TYPES, "spaced": SPACED}.get(a.types, a.types).split(), important(a.imatrix), [int(x) for x in a.cut.split(",") if x], a.each, a.once)
    os.makedirs(os.path.join(a.dir, "cache"), exist_ok=True)
    # in a mixed order, always the same: the first tests then stand for all of them, and the "min left" can be believed early
    arms.sort(key=lambda a: hashlib.sha256(a[0].encode()).digest())
    with open(os.path.join(a.dir, "arms.tsv"), "w", encoding="utf-8") as f:
        f.writelines(f"{n}\t{t}\t@{ty}\n" for n, items in arms for t, ty in items)
    json.dump({"notes": notes, "cuts": cuts, "arms": {n: items for n, items in arms}}, open(os.path.join(a.dir, "sweep.json"), "w"))
    say(f"part sweep: {len(T)} tensors, {len(arms)} tests: {sum(n.startswith('kind') for n, _ in arms)} of a kind of matrix at one width, "
        f"{sum(n.startswith('layer') for n, _ in arms)} of one layer, {sum(n.startswith('one') for n, _ in arms)} of one matrix; zones cut at layers {cuts}")  # fmt: skip


# --- what was measured --------------------------------------------------------------------------------------------------


def read_scores(path):
    """{arm: {text: (KLD, margin)}}"""
    out = defaultdict(dict)
    for l in open(path, encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 4:
            out[f[0]][f[1]] = (float(f[2]), float(f[3]))
    return out


def cost(score, noise):
    """one number an arm: the texts' mean, each over what reading the unchanged model in other batches gives. Noise never counts as nothing"""
    v = [max(k - noise.get(t, (0, 0))[0], 0.05 * noise.get(t, (0, 0))[0], 0.0) for t, (k, _) in score.items()]
    return sum(v) / len(v)


def curve(points):
    """price at any width from the measured ones: straight lines through the logs, carried on past the last with the last slope"""
    p = sorted((bits(t), math.log(max(v, 1e-12))) for t, v in points.items())

    def at(b):
        if len(p) == 1:
            return math.exp(p[0][1])
        i = min(max(sum(b > x for x, _ in p) - 1, 0), len(p) - 2)
        (x0, y0), (x1, y1) = p[i], p[i + 1]
        return math.exp(y0 + (y1 - y0) * (b - x0) / (x1 - x0))

    return at


def read_err(paths):
    out = defaultdict(dict)
    for p in paths:
        for l in open(p, encoding="utf-8"):
            f = l.rstrip("\r\n").split("\t")
            if len(f) >= 4 and l[0] != "#":
                out[f[0]][f[1].upper()] = float(f[3])
    return out


def settle(cells, kinds, rows, times=200):
    """cells {(layer, tensor kind): first guess}, scaled until they add up to `kinds` {kind: cost} and share it between the layers as `rows`
    {layer: cost} says. The kinds are measured whole, so they have the last word"""
    x = dict(cells)
    for _ in range(times):
        total = sum(x.values())
        want = {l: rows[l] for l in {c[0] for c in x} if l in rows}
        s = sum(want.values())
        if s > 0 and total > 0:
            now = defaultdict(float)
            for (l, k), v in x.items():
                now[l] += v
            mine = sum(now[l] for l in want)
            for c in x:
                if c[0] in want and now[c[0]] > 0:
                    x[c] *= want[c[0]] / s * mine / now[c[0]]
        now = defaultdict(float)
        for (l, k), v in x.items():
            now[k] += v
        for c in x:
            if now[c[1]] > 0:
                x[c] *= kinds[c[1]] / now[c[1]]
    return x


def prices(T, D, S, calc, missing=()):
    """-> ({tensor: {TYPE: price}}, {tensor: reason it has none})"""
    noise = S.get("(again)", {})
    M = {n: cost(s, noise) for n, s in S.items()}
    none = {n: "the engine does not load it to read text (a drafter's or a picture reader's part)" for n in missing}
    groups, layer, one = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for n, items in D["arms"].items():
        q = n.split("|")
        if n not in M:
            if all(t in none for t, _ in items):
                continue
            stop(f"the test {n} has no score: the sweep did not finish")
        if q[0] == "one":
            one[q[1]][q[2]] = M[n]
        elif q[0] == "kind":
            groups[q[1], q[2]][q[3]] = (M[n], [t for t, _ in items if t not in none])
        else:
            layer[int(q[1]), q[2]][q[3]] = M[n]
    P = defaultdict(dict)
    grouped = {t for by in groups.values() for _, ns in by.values() for t in ns}
    alone = {n: max(next(iter(by.values())), 1e-9) for n, by in one.items() if n in grouped}  # --once: measured alone, so its share of its kind is known

    def share(ns, t, even):
        """how a kind's measured cost is split: as each matrix alone was measured, else as calculated, else evenly"""
        g = {n: alone.get(n, 0.0) for n in ns}
        g = g if min(g.values()) > 0 else {n: calc.get(n, {}).get(t, 0.0) for n in ns}
        return g if min(g.values()) > 0 else {n: even(n) for n in ns}

    for n, by in one.items():
        if n in grouped:
            continue
        if by[min(by, key=bits)] == 0:
            none[n] = "squeezing it to its smallest type changes nothing: reading text never uses it"
        else:
            P[n] = dict(by)
    split = defaultdict(dict)  # (zone, half) -> {kind: {TYPE: (cost, tensors)}}
    for (z, k), by in groups.items():
        low = min(by, key=bits)
        if by[low][0] == 0 and T[by[low][1][0]][2] >= 2:
            none.update({t: "squeezing it to its smallest type changes nothing: reading text never uses it" for t in by[low][1]})
            continue
        first = LAY.match(by[low][1][0])
        if not first:
            for t, (v, ns) in by.items():
                P[ns[0]][t] = v
        elif z == "all":  # a small kind: the layers share it alike, or as calculated
            for t, (v, ns) in by.items():
                g = share(ns, t, lambda n: 1.0)
                for n in ns:
                    P[n][t] = v * g[n] / sum(g.values())
        else:
            split[z, half(first[2])][k] = by
    for (z, h), ks in split.items():
        for t in sorted({t for by in ks.values() for t in by}, key=bits):
            kinds, cells = {}, {}
            for k, by in ks.items():
                if t not in by:
                    continue
                v, ns = by[t]
                kinds[k] = max(v, 1e-12)
                g = share(ns, t, lambda n: float(T[n][0] * T[n][1]))
                s = sum(g.values())
                cells.update({(int(LAY.match(n)[1]), k): kinds[k] * g[n] / s for n in ns})
            rows = {l: curve(layer[l, h])(bits(t)) for l in {c[0] for c in cells} if (l, h) in layer}
            for (l, k), v in settle(cells, kinds, rows).items():
                P[f"blk.{l}.{k}"][t] = v
    return P, none


def cmd_prices(a):
    T, D = tensors(a.ref), json.load(open(os.path.join(a.dir, "sweep.json"), encoding="utf-8"))
    path = os.path.join(a.dir, "sweep.tsv")
    gone = [l.strip() for l in open(path + ".missing")] if os.path.exists(path + ".missing") else []
    S = read_scores(path)
    P, none = prices(T, D, S, read_err(a.calc), gone)
    rows, out, bad = [], [], []
    for n, (w, r, d, ty) in T.items():
        note = "; ".join(x for x in (none.get(n), D["notes"].get(n)) if x)
        got = P.get(n, {})
        if not got and not note:
            bad.append(n)
        free = d < 2 or bool(KEPT.search(n)) or set(got) == {"BF16"}
        if free or not got:  # one way to write it: it goes in the budget, not in the choice
            keep = ty if ty not in ("BF16", "F16", "F32") or n in none else "F32"
            if n in none and d >= 2 and quant("Q8_0") and w % 32 == 0:
                keep = "Q8_0"
            out.append(f"{n}\t{keep}\t{nbytes(w, r, keep)}\t0\n")
        else:
            out += [f"{n}\t{t}\t{nbytes(w, r, t)}\t{v:.6g}\n" for t, v in sorted(got.items(), key=lambda x: bits(x[0]))]
        rows.append("\t".join([n, str(w * r), " ".join(f"{t}:{v:.3g}" for t, v in sorted(got.items(), key=lambda x: bits(x[0]))) or "not measured", note]) + "\n")
    with open(os.path.join(a.dir, "report.tsv"), "w", encoding="utf-8") as f:
        f.writelines(["# tensor\tweights\tadded error by type\tnote\n", *rows])
    if bad:
        stop(f"{len(bad)} tensor(s) have neither a measurement nor a reason, e.g. {bad[:3]}")
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(out)
    ag = S.get("(again)", {})
    say(f"part sweep: {len(T)} tensors, {sum(n in P for n in T)} measured, {sum(n not in P for n in T)} with a reason instead (report.tsv)"
        + ("; reading the unchanged model in other batches: " + ", ".join(f"{t} {k:.2g}" for t, (k, _) in ag.items()) if ag else ""))  # fmt: skip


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
        if n not in P:
            stop(f"no price for {n}, which the plan squeezes to {t}")
        s += P[n][t] if t in P[n] else curve(P[n])(bits(t)) if len(P[n]) > 1 else next(iter(P[n].values()))
    return s


def judge(pred, real, off, apart=1.25):
    """-> (rows, [why not]). One common factor is allowed: a plan needs the order and the relative sizes, not the scale"""
    f = math.exp(sum(math.log(real[n] / pred[n]) for n in pred) / len(pred))
    rows = [(n, pred[n] * f, real[n], real[n] / (pred[n] * f)) for n in sorted(pred, key=real.get)]
    why = [f"{n} was foretold {p:.4f} and measured {r:.4f}" for n, p, r, x in rows if not 1 / off <= x <= off]
    for i, x in enumerate(rows):
        why += [f"{x[0]} measured closer than {y[0]}, the prices say the other way round" for y in rows[i + 1 :] if y[2] > apart * x[2] and y[1] < x[1]]
    return rows, why, f


def cmd_check(a):
    P = read_err([a.prices])
    S = read_scores(os.path.join(a.dir, "mixes-scores.tsv"))
    noise = S.get("(again)", {})
    L = mixes(a.mix)
    if len(L) < 3:
        sys.exit("part_sweep: check wants three plans or more")
    real = {n: cost(S[n], noise) for n in L if n in S}
    if set(real) != set(L):
        sys.exit(f"part_sweep: no score for {sorted(set(L) - set(real))}")
    rows, why, f = judge({n: foretold(P, x) for n, x in L.items()}, real, a.off)
    say(f"part sweep: summed prices against real mixed plans (common factor {f:.2f})")
    for n, p, r, x in rows:
        say(f"  {n}: foretold {p:.5f}, measured {r:.5f}, {x:.2f} times")
    json.dump({"factor": f, "rows": rows, "why": why, "prices": sha(a.prices), "far": max(foretold(P, x) for x in L.values())}, open(os.path.join(a.dir, "check.json"), "w"), indent=1)
    if why:
        stop("The parts don't add up to what real plans score, so no plan from these prices:", *["\n  " + w for w in why])
    say("part sweep: the parts add up")


def cmd_require(a):
    """right before a plan is made: these exact prices were measured, leave no tensor out, and were held against real plans"""
    T, p, why = tensors(a.ref), os.path.join(a.dir, "check.json"), []
    d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    if not d:
        why.append("the prices were never held against real plans (check)")
    elif d["prices"] != sha(a.prices):
        why.append(f"{a.prices} is not the table that was checked")
    else:
        why += d["why"]
    rep = {f[0]: f for f in (l.rstrip("\n").split("\t") for l in open(os.path.join(a.dir, "report.tsv"), encoding="utf-8"))} if os.path.exists(os.path.join(a.dir, "report.tsv")) else {}
    if x := [n for n in T if n not in rep or (rep[n][2] == "not measured" and not rep[n][3])]:
        why.append(f"{len(x)} tensor(s) have neither a measurement nor a reason, e.g. {x[0]}")
    if why:
        stop("No plan from these prices:", *["\n  " + w for w in why])
    say(f"part sweep: {os.path.basename(a.prices)} is measured, complete for {len(T)} tensors and checked")


def cmd_cover(a):
    """a plan's list against the model's own: every matrix that will be squeezed is named, nothing is named that isn't there"""
    T, L = tensors(a.ref), read_lines(a.lines)
    if x := [n for n in L if n not in T]:
        stop(f"{a.lines} names {len(x)} weights the model doesn't have, e.g. {x[0]}")
    if x := [n for n, (w, r, d, ty) in T.items() if d >= 2 and ty in ("F32", "F16", "BF16") and n.endswith("weight") and not KEPT.search(n) and n not in L]:
        stop(f"{a.lines} leaves out {len(x)} matrices, which llama-quantize would then squeeze to whatever it likes: {', '.join(x[:6])}")
    say(f"part sweep: {os.path.basename(a.lines)} names every matrix, {len(L)} of them")
    if a.prices:  # damage adds up while there is little of it. Past that it multiplies (Qwen3 0.6B: sums held up to a KLD of 0.6, and were 1.7 times off at 1.8)
        far, v = json.load(open(os.path.join(a.dir, "check.json"), encoding="utf-8"))["far"], foretold(read_err([a.prices]), L)
        if v > 1.25 * far:
            stop(f"{a.lines} is foretold {v:.4f}, and sums were only held against real plans up to {far:.4f}: check a plan squeezed this hard first")
        say(f"part sweep: foretold {v:.4f}, inside what was checked (up to {far:.4f})")


def cmd_build(a):
    inc = [f"-I{os.path.join(a.llama, d)}" for d in ("include", "ggml/include", "src", "common")]
    cmd = ["g++", "-O3", "-std=c++17", *inc, os.path.join(HERE, "part_sweep.cpp"), "-o", a.out, "-L" + a.bin, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath," + os.path.abspath(a.bin)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit("part_sweep: it did not build:\n" + r.stderr[-1500:])


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = {n: sub.add_parser(n) for n in ("build", "arms", "prices", "mixes", "check", "require", "cover")}
    for n in ("arms", "prices", "mixes", "check", "require", "cover"):
        P[n].add_argument("--ref", required=True)
        P[n].add_argument("--dir", required=n != "cover")
    for x in ("--llama", "--bin", "--out"):
        P["build"].add_argument(x, required=True)
    P["arms"].add_argument("--imatrix", default="")
    P["arms"].add_argument("--types", default="all", help="all, spaced, or a list")
    P["arms"].add_argument("--cut", default="", help="layers where the model changes, e.g. where its loop starts and ends")
    P["arms"].add_argument("--each", action="store_true", help="every matrix of every layer alone at every width: the strictest sweep, and the dearest")
    P["arms"].add_argument("--once", action="store_true", help="kinds by thirds at every width, and every matrix alone at about 3 bits instead of each layer's halves")
    P["prices"].add_argument("--calc", nargs="*", default=[])
    P["prices"].add_argument("--out", required=True)
    for n in ("mixes", "check"):
        P[n].add_argument("--mix", action="append", required=True)
    P["check"].add_argument("--prices", required=True)
    P["require"].add_argument("--prices", required=True)
    P["check"].add_argument("--off", type=float, default=1.5)
    P["cover"].add_argument("--lines", required=True)
    P["cover"].add_argument("--prices", default="", help="with --dir: also stop when the plan is squeezed harder than any plan the check measured")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
