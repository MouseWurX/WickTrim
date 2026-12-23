#!/usr/bin/env python3
"""Which expert weights the in-between Cascade 3 files take from which of our three finished files.

    python runs/cascade-sizes/casplan.py SIZE_GB...      prints the plan for each size (15.2 16 17 17.98 were made)

The 14.31, 17.98 and 18.90 GB files hold the same 46 expert weights, rounded at Q2_0 (23 of them), MXFP4 and IQ4_NL. Each weight is taken
from one of the three, so that the expected drift is as small as the size allows. The expected drift of a weight:
  Q2_0    its layer's measured cost at 2 bits (cascade-14gb/probe-kld.tsv), shared inside the layer by the price tables (prices/cascade)
  MXFP4   its step from IQ4_NL to MXFP4 in the price tables
  IQ4_NL  its step from Q5_0 to IQ4_NL in the price tables
Each of the three is then multiplied by one number, so that it adds up to the drift we measured between our finished files.
The search is exact (dynamic programming over the bytes); tools/rebuild_plans.py compares the plans with the published files. No model and no graphics card are needed, only Python.

The expected drift came out 15% to 24% below the measured one (docs/studies.md, 31 and 32): choosing the weights that look cheapest favours
the ones whose price is too low."""

import csv
import glob
import json
import os
import re
import sys

RUNS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# KLD on wikitext-2 of our finished files (scores/), and the bytes of the 14.31 GB one
KLD_14, KLD_18, KLD_19, KLD_23, BYTES_14 = 0.124644, 0.052595, 0.036623, 0.0315, 14308277888
UNIT = 19955712  # every type's size is a whole number of these above Q2_0's

layer = lambda name: int(re.match(r"blk\.(\d+)\.", name)[1])


def read():
    """-> prices: weight -> type -> (bytes, drift); the layers' measured cost at 2 bits; the weights our 14.31 GB file has at Q2_0"""
    prices, low = {}, set()
    for path in sorted(glob.glob(os.path.join(RUNS, "prices", "cascade", "err-*.tsv"))):
        for line in open(path):
            name, kind, size, drift = line.split("\t")[:4]
            prices.setdefault(name, {})[kind] = (int(size), float(drift))
    rows = {r[0]: float(r[1]) for r in csv.reader(open(os.path.join(RUNS, "cascade-14gb", "probe-kld.tsv")), delimiter="\t") if r[0][0] != "#"}
    probes = {int(k[6:]): v - rows["FRAME"] for k, v in rows.items() if k.startswith("PROBE-")}
    for line in open(os.path.join(RUNS, "cascade-14gb", "WICK-14GB-R-MXFP4.txt")):
        name, kind = line.split()
        if kind.upper() == "Q2_0" and name in prices:
            low.add(name)
    return prices, probes, low


def budget(gb):
    """the bytes the whole file may have: the size asked for, plus 6 MB"""
    return round(gb * 1e9 + 6e6)


def plan(gb):
    """-> expected KLD, bytes of the file, weight -> type"""
    prices, probes, low = read()
    names = sorted(prices)
    share = lambda n: prices[n]["Q2_0"][1] / sum(prices[m]["Q2_0"][1] for m in names if layer(m) == layer(n))
    two = {n: probes[layer(n)] * share(n) for n in names}
    step = lambda n, worse, better: prices[n][worse][1] - prices[n][better][1]
    k = (KLD_14 - KLD_18) / sum(two[n] for n in names if n in low)
    c = (KLD_18 - KLD_19) / sum(step(n, "MXFP4", "IQ4_NL") for n in names)
    e = (KLD_19 - KLD_23) / sum(step(n, "IQ4_NL", "Q5_0") for n in names)

    def cost(n, kind):
        nl = e * step(n, "IQ4_NL", "Q5_0")
        four = c * step(n, "MXFP4", "IQ4_NL") + nl
        return {"IQ4_NL": nl, "MXFP4": four, "Q2_0": k * two[n] + four}[kind]

    small = prices[names[0]]["Q2_0"][0]
    best = {0: (0.0, ())}  # units spent -> the least drift for them, and the types that give it
    for n in names:
        new = {}
        for spent, (drift, kinds) in best.items():
            for kind in ("Q2_0", "MXFP4", "IQ4_NL"):
                if kind == "Q2_0" and n not in low:
                    continue  # no finished file has it at 2 bits
                at, d = spent + round((prices[n][kind][0] - small) / UNIT), drift + cost(n, kind)
                if at not in new or d < new[at][0]:
                    new[at] = (d, kinds + (kind,))
        best = new
    rest = BYTES_14 - sum(prices[n]["Q2_0" if n in low else "MXFP4"][0] for n in names)
    drift, spent, kinds = min((d, u, t) for u, (d, t) in best.items() if rest + len(names) * small + u * UNIT <= budget(gb))
    return drift + KLD_23, rest + sum(prices[n][t][0] for n, t in zip(names, kinds)), dict(zip(names, kinds))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for gb in map(float, sys.argv[1:]):
        kld, size, types = plan(gb)
        print(json.dumps({"bytes": size, "priced": round(kld, 4), **{t: [n for n in types if types[n] == t] for t in ("Q2_0", "IQ4_NL")}}, indent=1))


if __name__ == "__main__":
    main()
