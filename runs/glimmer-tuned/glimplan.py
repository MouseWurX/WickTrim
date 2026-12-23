#!/usr/bin/env python3
"""Plan the remade Glimmer files again from the published prices and scores, and compare them with the plans the run used.

    python3 runs/glimmer-tuned/glimplan.py

The prices are put right twice before the planner sees them. First each layer, on the scale of six layers that were squeezed alone
(plain_correct.py, as for our first Glimmer files). Then the parts inside the layers: twelve groups of matrices were squeezed one at a
time (glimsplit.sh; the scores are runs/scores/glimmer-split-*.tsv), and the prices of each group are scaled to what it really cost.
Wikipedia and code count the same. 11 is the plan of the released file; 12 and 14 are the two sizes on hold."""
import glob
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(HERE)
SCRIPTS = os.path.join(RUNS, "..", "src", "wicktrim", "scripts")
sys.path[:0] = [HERE, SCRIPTS]
import glimsplit as split  # noqa: E402
from bits_pick import clean_ladder, pick  # noqa: E402

# the most bytes the 416 planned matrices may take. The first is our first 3-bit file's, plus what the output layer frees at Q5_K; in the others 1,699,780,896 bytes go to the rest of the file
SIZES = {"11": 9799831808, "12": 12420000000 - 1699780896, "14": 14100000000 - 1699780896}


def scaled(table):
    """{(part of the model, kind of matrix): what its prices have to be multiplied by}"""
    theirs = split.read_lines(os.path.join(HERE, "types", "XYLO.lines"))
    one, said = split.said(table, theirs)
    scale = []
    for text in ("wiki", "code"):
        kld = split.read_kld(os.path.join(RUNS, "scores", f"glimmer-split-{text}.tsv"))
        real = {g: max(kld[g][0] - kld["XYLO"][0], 0.05 * said[g], 1e-5) for g in said}
        scale.append({c: v / kld["PLAN-3"][0] for c, v in split.factors(one, real).items()})
    return {c: (scale[0][c] + scale[1][c]) / 2 for c in scale[0]}


def plans():
    """{size: {matrix: type}}"""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, os.path.join(SCRIPTS, "plain_correct.py"), "--err", *sorted(glob.glob(os.path.join(RUNS, "prices", "glimmer", "err-*.tsv"))),
                        "--kld", os.path.join(RUNS, "glimmer-3bit", "probe-kld.tsv"), "--out", tmp], check=True, stdout=subprocess.DEVNULL)
        table = split.read_tables(sorted(glob.glob(os.path.join(tmp, "err-*.tsv"))))
    scale, types, out = scaled(table), [t for t in split.BITS if t not in ("q2_k", "q3_k")], {}
    for size, budget in SIZES.items():
        parts = [{"name": n, "ladder": clean_ladder([{"type": t, "bytes": split.size(table[n], t), "err": split.price(table[n], t) * scale[split.cell(n)]} for t in types])} for n in sorted(table)]
        pick(parts, budget)
        out[size] = {p["name"]: p["ladder"][p["pick"]]["type"].upper() for p in parts}
    return out


def used(size):
    return {n: t.upper() for n, t in split.read_lines(os.path.join(HERE, "plans", f"{size}.lines")).items()}


if __name__ == "__main__":
    for size, plan in plans().items():
        there = used(size)
        print(f"{size} GB: {sum(plan[n] != there[n] for n in plan)} of {len(plan)} matrices differ")
