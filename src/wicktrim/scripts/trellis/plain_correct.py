#!/usr/bin/env python3
"""Put the drift tables on the scale of real KLD, layer by layer (Dec 22 2026, Glimmer).

    plain_correct.py --err err-*.tsv --kld probe/kld.tsv --out DIR [--type IQ2_XXS] [--check NAME=types.tsv=KLD ...]

plain_probe.py measures the real KLD of a few layers, each squeezed alone to --type. Where the tables mis-rank layers (Glimmer:
they fell 100x from front to back while the real cost rose 5x) a plan from them is worse than stock. Here every layer's drifts
are multiplied so that its --type total equals its measured KLD gain, or for a layer between two measured ones the value
between them (on a log scale; past the ends, the nearest one). What the tables say inside a layer (which tensor, which type) is kept.
--check predicts a file's KLD gain (the sum over its tensors; types.tsv: name, type) beside the measured one. Glimmer's four
files, none of them used for the correction: 0.021 predicted, 0.020 measured; 0.113, 0.104; 0.099, 0.124; 0.276, 0.344. The raw tables
had put the worst file and the second best about level."""
import argparse, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from plain_probe import read_kld  # noqa: E402

lay = lambda n: int(re.match(r"blk\.(\d+)\.", n)[1])


def rows(paths):
    out = []
    for p in paths:
        for l in open(p, encoding="utf-8"):
            f = l.rstrip("\r\n").split("\t")
            if len(f) >= 4 and re.match(r"blk\.\d+\.", f[0]): out.append((p, f[0], f[1], int(f[2]), float(f[3])))
    return out


def factors(rs, kld, ty):
    """{layer: what to multiply its drifts by}"""
    if "FRAME" not in kld: sys.exit("plain_correct: no FRAME row in the probe table")
    f0, fpm = kld["FRAME"]; real = {}
    for k, (v, pm) in kld.items():
        m = re.fullmatch(r"PROBE-(\d+)", k)
        if m: real[int(m[1])] = max(v - f0, math.hypot(pm, fpm))  # a gain under its margin counts at the margin
    if len(real) < 3: sys.exit("plain_correct: fewer than 3 measured layers")
    pred = {}
    for _, n, t, _, d in rs: pred[lay(n)] = pred.get(lay(n), 0.0) + (d if t == ty else -d if t == "Q8_0" else 0.0)
    if min(pred.values()) <= 0: sys.exit(f"plain_correct: a layer has no {ty} drift over Q8_0")
    ks = sorted(real)
    def at(L):
        if L <= ks[0]: return real[ks[0]]
        for a, b in zip(ks, ks[1:]):
            if L <= b: w = (L - a) / (b - a); return math.exp((1 - w) * math.log(real[a]) + w * math.log(real[b]))
        return real[ks[-1]]
    return {L: at(L) / pred[L] for L in pred}


def cost(opts, t):
    """a type's drift for one tensor; Q4_K, which the tables lack, sits between IQ4_XS and Q5_K by its bits (log drift)"""
    t = re.sub(r"^(Q\d_K)_[SML]$", r"\1", t)
    if t in opts: return opts[t]
    if t == "Q4_K": w = (4.5 - 4.25) / (5.5 - 4.25); return math.exp((1 - w) * math.log(opts["IQ4_XS"]) + w * math.log(opts["Q5_K"]))
    sys.exit(f"plain_correct: no drift for type {t}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--err", nargs="+", required=True); ap.add_argument("--kld", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--type", default="IQ2_XXS"); ap.add_argument("--check", action="append", default=[])
    a = ap.parse_args(); rs = rows(a.err); c = factors(rs, read_kld(a.kld), a.type); os.makedirs(a.out, exist_ok=True); d2 = {}
    for p in dict.fromkeys(r[0] for r in rs):
        with open(os.path.join(a.out, os.path.basename(p)), "w") as f:
            for q, n, t, b, d in rs:
                if q == p: f.write(f"{n}\t{t}\t{b}\t{d * c[lay(n)]:.6g}\n"); d2.setdefault(n, {})[t] = d * c[lay(n)]
    print(f"plain_correct: {len(c)} layers, factors {min(c.values()):.3g} to {max(c.values()):.3g}")
    for s in a.check:
        name, f, k = s.split("="); ty = dict(l.split()[:2] for l in open(f) if l.startswith("blk.")); miss = set(d2) - set(ty)
        if miss: sys.exit(f"plain_correct: {name}: {len(miss)} planned tensors have no type, e.g. {sorted(miss)[0]}")
        print(f"check {name}: KLD gain predicted {sum(cost(d2[n], ty[n]) for n in d2):.4f}" + (f", measured {k}" if k else ""))


if __name__ == "__main__":
    main()
