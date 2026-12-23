#!/usr/bin/env python3
"""Pick a type for every weight at exactly a stock file's bytes, and count writing speed too.

  plan_speed.py FILES.json STOCK.txt OUT_DIR NAME=LAMBDA ... prices.tsv ...

plain_plan.py takes the least drift for the bytes. Some types decode faster than others on a given card, so a plan full of slow
ones writes slower than the stock file. This one takes the least of

  drift + LAMBDA x extra milliseconds per written word

so a bigger LAMBDA keeps more weights at the type that writes fastest. LAMBDA 0 gives plain_plan.py's answer.

  FILES.json   measured files: {"types/STOCK-IQ4_XS.txt": 62, ...}, type list and words per second, paths beside FILES.json.
               From these a least-squares fit gives the milliseconds a billion weights take at each kind of type
  STOCK.txt    the stock file to match, one "name<tab>type" a line. Its bytes on the priced weights are the budget
  OUT_DIR      gets NAME.txt, one type list for each LAMBDA
  prices.tsv   the price tables from plain_drift.py (after plain_correct.py)

Glimmer's IQ4_XS file: F1=0.005 F2=0.006 F3=0.0068 F4=0.008. All four were timed on the card and F4 was kept (runs/README.md)."""

import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bits_pick import clean_ladder, pick  # noqa: E402

# types that decode at about the same speed count as one kind
KIND = {
    "iq2_xxs": "iq3",
    "iq2_s": "iq3",
    "iq3_xxs": "iq3",
    "iq3_s": "iq3",
    "iq4_xs": "iq4",
    "q4_k": "q4",
    "q5_k": "q5",
    "q6_k": "q6",
    "q8_0": "q6",
}
KINDS = ("iq3", "iq4", "q4", "q5", "q6")


def read_types(path):
    return [line.rstrip("\n").split("\t") for line in open(path)]


def fit(rows, speeds):
    """milliseconds per billion weights for each kind of type: least squares by gradient steps, none below zero"""
    A = np.array(rows)
    y = 1000 / np.array(speeds, float)
    x = np.full(A.shape[1], 0.7)
    for _ in range(200000):
        x = np.maximum(0, x - 0.0002 * A.T @ (A @ x - y))
    return x


def main(files, stock, out, *rest):
    mixes = [a.split("=") for a in rest if "=" in a]
    price = {}  # weight -> type -> (bytes, drift)
    for path in (a for a in rest if "=" not in a):
        for line in open(path):
            if line.strip() and line[0] != "#":
                n, t, b, d = line.split("\t")[:4]
                price.setdefault(n, {})[t.lower()] = (int(b), float(d))
    billions = {n: o["q8_0"][0] * 8 / 8.5 / 1e9 for n, o in price.items()}  # Q8_0 is 8.5 bits a weight

    def planned(path):
        return {n: t for n, t in read_types(path) if n in billions}

    def by_kind(types):
        c = collections.Counter()
        for n, t in types.items():
            c[KIND[t]] += billions[n]
        return [c[k] for k in KINDS]

    speed = json.load(open(files))
    here = os.path.dirname(os.path.abspath(files))
    ms = fit([by_kind(planned(os.path.join(here, f))) for f in speed], list(speed.values()))
    cost = dict(zip(KINDS, ms))
    print("ms a billion weights:", ", ".join(f"{k} {v:.3f}" for k, v in cost.items()))

    st = planned(stock)
    budget = sum(price[n][t][0] for n, t in st.items())

    def drift(types):
        return sum(price[n][t][1] for n, t in types.items())

    def words_per_second(types):
        return 1000 / float(np.array(by_kind(types)) @ ms)

    for name, lam in mixes:
        parts = []
        for n, o in sorted(price.items()):
            ladder = []
            for t, (b, d) in o.items():
                slower = cost[KIND[t]] - cost["iq4"]
                ladder.append({"type": t, "bytes": b, "err": d + float(lam) * billions[n] * slower})
            parts.append({"name": n, "fixed": None, "ladder": clean_ladder(ladder)})
        used = pick(parts, budget)
        types = {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts}
        with open(os.path.join(out, name + ".txt"), "w") as f:
            f.writelines(f"{n}\t{types.get(n, t)}\n" for n, t in read_types(stock))
        print(
            f"{name}: drift {100 * drift(types) / drift(st):.0f}% of stock, "
            f"fitted speed {100 * words_per_second(types) / words_per_second(st):.1f}% of stock, {used} of {budget} bytes"
        )


if __name__ == "__main__":
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    main(*sys.argv[1:])
