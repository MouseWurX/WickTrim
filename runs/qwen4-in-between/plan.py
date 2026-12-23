#!/usr/bin/env python3
"""Plan the four in-between Qwen 4 sizes so that as little as possible has to be rounded anew (study 35).

    python3 runs/qwen4-in-between/plan.py            # compare with the plans the run used
    python3 runs/qwen4-in-between/plan.py --out DIR  # also write DIR/24.tsv, 25.tsv, 27.tsv, 29.tsv

Prices come from runs/prices/qwen4. published.tsv holds the type and bytes of every planned matrix in our four files that
were already public: 3 (IQ3_XXS), 4 (IQ4_XS), 4K (Q4_K_M) and 5 (Q5_K_M). The bytes each size may spend are in
plans/plan.json: what ISTA DASLab's IQ2_S, Q2_K_XL, IQ3_S and Q3_K_XL files give the same matrices.

The planner is the usual one (bits_pick.py). What differs is what it may choose from:
- a matrix may take the type it has in one of the four public files for free, because it is already rounded there;
- or IQ2_XXS, IQ2_S, IQ3_XXS or IQ3_S, with PENALTY added to its price for each billion weights to round anew;
- a matrix rounded for one size is free for the other three, so the sizes are planned in turn, four times over.
"""
import argparse
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "wicktrim", "scripts"))
from bits_pick import clean_ladder, pick  # noqa: E402

NEW, PENALTY = ("IQ2_XXS", "IQ2_S", "IQ3_XXS", "IQ3_S"), 3e-5
ORDER, TURNS = ("29", "27", "25", "24"), 4


def read_prices():
    """{matrix: {type: (bytes, drift)}}"""
    prices = {}
    for path in sorted(glob.glob(os.path.join(HERE, "..", "prices", "qwen4", "err-*.tsv"))):
        for line in open(path):
            name, kind, size, drift = line.split("\t")[:4]
            prices.setdefault(name, {})[kind] = (int(size), float(drift))
    return prices


def read_published():
    """{matrix: {file: (type, bytes)}}"""
    rows = [line.rstrip("\n").split("\t") for line in open(os.path.join(HERE, "published.tsv"))][1:]
    return {r[0]: {f: (r[1 + 2 * i], int(r[2 + 2 * i])) for i, f in enumerate(("3", "4", "4K", "5"))} for r in rows}


def price(ladder, kind, size):
    """The measured price, or for a type that was not priced, a value between its neighbours in size."""
    if kind in ladder:
        return ladder[kind][1]
    steps = sorted(ladder.values())
    for (b0, d0), (b1, d1) in zip(steps, steps[1:]):
        if b0 <= size <= b1:
            w = (size - b0) / (b1 - b0)
            return math.exp((1 - w) * math.log(d0) + w * math.log(d1))
    raise ValueError(f"no price near {kind}")


def plan(prices, published, budgets):
    """{size: {matrix: type}}"""
    billions = {n: p["Q8_0"][0] / 8.5 * 8 / 1e9 for n, p in prices.items()}
    chosen = {s: {} for s in budgets}
    for _ in range(TURNS):
        for size in ORDER:
            rounded = {item for s in budgets if s != size for item in chosen[s].items()}
            parts = []
            for n in sorted(prices):
                options = [{"type": t, "bytes": b, "err": price(prices[n], t, b)} for t, b in published[n].values()]
                have = {o["type"] for o in options}
                for t in NEW:
                    if t in prices[n] and t not in have:
                        b, d = prices[n][t]
                        options.append({"type": t, "bytes": b, "err": d + (0 if (n, t) in rounded else PENALTY * billions[n])})
                parts.append({"name": n, "fixed": None, "ladder": clean_ladder(options)})
            pick(parts, budgets[size])
            chosen[size] = {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts}
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write the plans here")
    a = ap.parse_args()
    prices, published = read_prices(), read_published()
    budgets = {s: v["bytes"] for s, v in json.load(open(os.path.join(HERE, "plans", "plan.json"))).items()}
    for size, types in sorted(plan(prices, published, budgets).items()):
        used = dict(line.split("\t")[:2] for line in open(os.path.join(HERE, "plans", size + ".tsv")))
        off = [f"{n}: {types[n]} here, {used[n]} in the file" for n in types if types[n] != used[n]]
        print(f"{size} GB: {len(off)} of {len(types)} matrices differ" + "".join("\n  " + o for o in off))
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, size + ".tsv"), "w") as f:
                for n in sorted(types, key=lambda n: (int(n.split(".")[1]), n)):
                    source = next((k for k, (t, _) in published[n].items() if t == types[n]), "new")
                    f.write(f"{n}\t{types[n]}\t{source}\n")


if __name__ == "__main__":
    main()
