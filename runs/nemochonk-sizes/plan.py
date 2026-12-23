#!/usr/bin/env python3
"""Plan the 34 and 46 GB NemoChonk files again from the published prices, and compare them with the plans the run used.

    python3 runs/nemochonk-sizes/plan.py

These files are put together from finished pieces, so each expert matrix can take only one of three types:
- the type it has in our 29.8 GB file, already rounded (runs/nemochonk-2bit/WICK-2-IQ2_XXS.txt);
- IQ3_XXS, which every expert was rounded to for the 40 GB file;
- MXFP4, as Mistral ships it, which adds no drift.
Everything outside the experts stays as it is in the release.

The prices are put right in three steps before the planner sees them, as in the run: each layer is scaled to what it really cost
when squeezed alone (probe-kld.tsv), the up and the down experts to what three layers showed with only the up experts squeezed
(rows UP- of runs/scores/nemochonk-sizes-*.tsv), and each type to the error our rounding leaves (gain.json)."""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(HERE)
SCRIPTS = os.path.join(RUNS, "..", "src", "wicktrim", "scripts")
sys.path.insert(0, SCRIPTS)
import plain_plan  # noqa: E402

RELEASE, SHIPPED = 53382640032, 855638016   # bytes of Mistral's file, and of one of its 56 expert matrices at MXFP4
SIZES = {"34": 34000000000, "46": 46000000000}   # the most bytes a whole file may take


def rows(*path):
    with open(os.path.join(*path)) as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip() and line[0] != "#"]


def side(name):
    return "up" if "_up_" in name else "down"


def prices(tmp):
    """{(matrix, type): (bytes, drift after our rounding)}"""
    table = os.path.join(RUNS, "prices", "nemochonk", "err-experts.tsv")
    subprocess.run([sys.executable, os.path.join(SCRIPTS, "plain_correct.py"), "--err", table, "--kld", os.path.join(HERE, "probe-kld.tsv"),
                    "--type", "IQ3_XXS", "--out", tmp], check=True, stdout=subprocess.DEVNULL)
    table = rows(tmp, "err-experts.tsv")
    alone = {}
    for text in ("wiki", "code"):
        for r in rows(RUNS, "scores", f"nemochonk-sizes-{text}.tsv"):
            alone[r[0]] = alone.get(r[0], 0) + float(r[1]) / 2
    priced = {(int(re.search(r"\d+", n)[0]), side(n)): float(d) for n, t, _, d in table if t == "IQ3_XXS"}
    ratio = {"up": [], "down": []}
    for name in alone:
        if name.startswith("UP-"):
            layer, up, both = int(name[3:]), alone[name], alone["PROBE-" + name[3:]]
            ratio["up"].append(up / priced[layer, "up"])
            ratio["down"].append(max(both - up, 0.02 * up) / priced[layer, "down"])
    scale = {k: statistics.median(v) for k, v in ratio.items()}
    with open(os.path.join(HERE, "gain.json")) as f:
        left = json.load(f)
    return {(n, t): (int(b), float(d) * scale[side(n)] * left[side(n)][t]) for n, t, b, d in table}


def plans():
    """{size: {matrix: type}}"""
    with tempfile.TemporaryDirectory() as tmp:
        price = prices(tmp)
    two = {n: t.upper() for n, t in (line.split() for line in open(os.path.join(RUNS, "nemochonk-2bit", "WICK-2-IQ2_XXS.txt")))}
    ladder = {n: {"IQ3_XXS": price[n, "IQ3_XXS"], "MXFP4": (SHIPPED, 0.0), two[n]: price[n, two[n]]} for n in sorted(two)}
    out = {}
    for size, total in SIZES.items():
        parts, _ = plain_plan.plan(ladder, total - (RELEASE - len(ladder) * SHIPPED))
        out[size] = {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts}
    return out


def used(size):
    with open(os.path.join(HERE, f"plan-{size}.json")) as f:
        return json.load(f)["tensors"]


if __name__ == "__main__":
    for size, plan in plans().items():
        there = used(size)
        print(f"{size} GB: {sum(plan[n] != there[n] for n in plan)} of {len(plan)} expert matrices differ")
