#!/usr/bin/env python3
"""Check the prices against real measurements before a plan trusts them.

    plain_probe.py --pick 4 --err prices.tsv ...        prints the layers to measure, spread over the ones with prices
    plain_probe.py --err prices.tsv ... --kld probe/kld.tsv --type IQ2_XXS --layers 5,20,35,48 [--limit 8] [--out probe.txt]

A few layers are squeezed to --type, one at a time, with the rest of the model at 8 bits, and each file's real KL divergence
is measured. The ratio of measured to predicted should be about the same for every layer, because the plan needs only the
order and the relative sizes. When the largest ratio is more than --limit times the smallest, the prices rank layers wrongly
and the exit code is 2. plain_correct.py can then put them right.

We added this after Glimmer: the prices said layers 27 to 51 barely mattered, the plan put them at 2 bits, and the file came
out over 3 times worse than llama.cpp's. A layer whose measured cost is under its own error margin counts at that margin, so
noise can't pass a layer the prices got wrong.
"""

import argparse, math, re, sys
from collections import defaultdict


def read_err(paths):
    d = defaultdict(dict)  # layer -> {type: summed drift}
    for p in paths:
        for l in open(p, encoding="utf-8"):
            f = l.rstrip("\r\n").split("\t")
            m = re.match(r"blk\.(\d+)\.", f[0]) if len(f) >= 4 else None
            if m:
                d[int(m[1])][f[1]] = d[int(m[1])].get(f[1], 0.0) + float(f[3])
    return d


def read_kld(path):
    r = {}
    for l in open(path, encoding="utf-8"):
        f = l.rstrip("\r\n").split("\t")
        if l.strip() and not l.startswith("#") and len(f) >= 3:
            r[f[0]] = (float(f[1]), float(f[2]))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--err", nargs="+", required=True)
    ap.add_argument("--kld")
    ap.add_argument("--type", default="IQ2_XXS")
    ap.add_argument("--layers", default="")
    ap.add_argument("--pick", type=int, default=0)
    ap.add_argument("--limit", type=float, default=8.0)
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--regex",
        type=int,
        default=None,
        help="print a --tensor-type pattern for exactly the tables' tensors of this layer",
    )
    a = ap.parse_args()
    if a.regex is not None:  # the probe quantizes what the tables priced, nothing more (Cascade: experts only)
        # a tensor the tables hold only at 8 bits or more (no gradient to price it, plain_drift.py) stays there in the probe too
        names = sorted(
            {
                f[0]
                for p in a.err
                for f in (l.split("\t") for l in open(p, encoding="utf-8"))
                if f[0].startswith(f"blk.{a.regex}.") and f[1] not in ("Q8_0", "BF16", "F16", "F32", "F64")
            }
        )
        if not names:
            sys.exit(f"plain_probe: no tensor of layer {a.regex} in the tables")
        print("^(" + "|".join(re.escape(n) for n in names) + ")$")
        return
    err = read_err(a.err)
    if a.pick:
        ls = sorted(err)
        n = len(ls)
        pick = sorted({ls[min(n - 1, round(q * (n - 1)))] for q in [(i + 0.5) / a.pick for i in range(a.pick)]})
        print(" ".join(map(str, pick)))
        return
    k = read_kld(a.kld)
    if "FRAME" not in k:
        sys.exit("plain_probe: no FRAME row in the probe KLD table")
    f0, fpm = k["FRAME"]
    rows, ratios = [], []
    for L in [int(x) for x in a.layers.replace(",", " ").split()]:
        n = f"PROBE-{L}"
        if n not in k or a.type not in err.get(L, {}):
            rows.append(f"layer {L}: not measured")
            continue
        real, pm = k[n][0] - f0, math.hypot(k[n][1], fpm)
        pred = err[L][a.type] - err[L].get("Q8_0", 0.0)
        used = max(real, pm)
        r = used / pred if pred > 0 else float("inf")
        ratios.append(r)
        rows.append(
            f"layer {L}: real KLD gain {real:.5f} +-{pm:.5f}, predicted drift {pred:.5f}, ratio {r:.3g}"
            + (" (under its margin: counted at the margin)" if real < pm else "")
        )
    spread = (max(ratios) / min(ratios)) if len(ratios) >= 2 and min(ratios) > 0 else None
    ok = spread is not None and spread <= a.limit
    msg = (
        "\n".join(rows)
        + "\n"
        + (
            f"spread of real/predicted across layers: {spread:.1f}x (limit {a.limit:g}x): "
            if spread is not None
            else "too few probes measured: "
        )
        + ("the tables rank layers as real KLD does" if ok else "the tables MIS-RANK layers; no plan from them")
    )
    print(msg)
    if a.out:
        open(a.out, "w").write(msg + "\n")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
