"""How the plans of the files published before Dec 24 2026 were made from their price tables, kept so that anyone can check them.

Those prices were calculated, not measured, and they were wrong too often: that is why part_sweep.py measures every part now and why nothing here
can plan a new file. These functions read only the tables published in runs/prices, write nothing, and tools/rebuild_plans.py and the three plan.py
records in runs/ compare what comes out with the published files."""
import collections
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")
sys.path.insert(0, os.path.join(HERE, "src", "wicktrim", "scripts"))
from bits_pick import clean_ladder, pick  # noqa: E402

layer = lambda n: int(re.match(r"blk\.(\d+)\.", n)[1])


def table(paths):
    """{weight: {type: (bytes, drift)}} of tables in runs/prices"""
    out = {}
    for p in paths:
        if os.path.commonpath([os.path.realpath(p), os.path.realpath(os.path.join(RUNS, "prices"))]) != os.path.realpath(os.path.join(RUNS, "prices")):
            raise SystemExit("old_prices: only the published tables in runs/prices. To plan a new file, measure every part with part_sweep.py")
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.startswith("blk."):
                    n, t, b, d = line.split("\t")[:4]
                    out.setdefault(n, {})[t] = (int(b), float(d))
    return out


def on_measured_layers(prices, probes, ty="IQ2_XXS"):
    """every layer's prices times one number, so that its total at `ty` is what the layer cost when it was squeezed alone. probes: the published table of those
    measurements. A layer between two measured ones gets the value between them, on a log scale"""
    kld = {f[0]: (float(f[1]), float(f[2])) for f in (l.split("\t") for l in open(probes, encoding="utf-8") if l.strip() and l[0] != "#")}
    f0, fpm = kld["FRAME"]
    real = {int(k[6:]): max(v - f0, math.hypot(pm, fpm)) for k, (v, pm) in kld.items() if re.fullmatch(r"PROBE-\d+", k)}
    said = collections.Counter()
    for n, o in prices.items():
        for t, (_, d) in o.items():
            said[layer(n)] += d if t == ty else -d if t == "Q8_0" else 0.0
    ks = sorted(real)

    def at(L):
        if L <= ks[0]:
            return real[ks[0]]
        for a, b in zip(ks, ks[1:]):
            if L <= b:
                w = (L - a) / (b - a)
                return math.exp((1 - w) * math.log(real[a]) + w * math.log(real[b]))
        return real[ks[-1]]

    factor = {L: at(L) / said[L] for L in said}
    return {n: {t: (b, float(f"{d * factor[layer(n)]:.6g}")) for t, (b, d) in o.items()} for n, o in prices.items()}


def plan(prices, budget):
    """{weight: type}: the lowest summed price in `budget` bytes"""
    parts = [{"name": n, "fixed": None, "ladder": clean_ladder([{"type": t, "bytes": b, "err": d} for t, (b, d) in o.items()])} for n, o in sorted(prices.items())]
    if pick(parts, budget) > budget:
        raise SystemExit("old_prices: over the budget")
    return {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts}


# Glimmer's IQ4_XS file only: types that write at about the same speed count as one kind, and slow ones paid for the time they cost
KIND = {"iq2_xxs": "iq3", "iq2_s": "iq3", "iq3_xxs": "iq3", "iq3_s": "iq3", "iq4_xs": "iq4", "q4_k": "q4", "q5_k": "q5", "q6_k": "q6", "q8_0": "q6"}
KINDS = ("iq3", "iq4", "q4", "q5", "q6")


def plan_with_speed(prices, speeds, budget, weight):
    """speeds: runs/glimmer-iq4xs/files.json, type lists and the words a second they wrote"""
    import numpy as np

    billions = {n: o["Q8_0"][0] * 8 / 8.5 / 1e9 for n, o in prices.items()}

    def by_kind(path):
        c = collections.Counter()
        for n, t in (l.rstrip("\n").split("\t") for l in open(path)):
            if n in billions:
                c[KIND[t]] += billions[n]
        return [c[k] for k in KINDS]

    files = json.load(open(speeds))
    A, y = np.array([by_kind(os.path.join(os.path.dirname(speeds), f)) for f in files]), 1000 / np.array(list(files.values()), float)
    ms = np.full(len(KINDS), 0.7)   # milliseconds a billion weights take at each kind: least squares, none below zero
    for _ in range(200000):
        ms = np.maximum(0, ms - 0.0002 * A.T @ (A @ ms - y))
    slow = dict(zip(KINDS, ms))
    dear = {n: {t: (b, d + weight * billions[n] * (slow[KIND[t.lower()]] - slow["iq4"])) for t, (b, d) in o.items()} for n, o in prices.items()}
    return plan(dear, budget)
