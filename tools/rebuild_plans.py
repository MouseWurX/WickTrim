#!/usr/bin/env python3
"""Remake the plans of the published files from the published price tables, and compare them with the files themselves.

    python tools/rebuild_plans.py             compare with the type lists in runs/
    python tools/rebuild_plans.py --online    compare with the types in the published files' own headers on Hugging Face

A few seconds on any computer, no graphics card, no model download; only numpy is needed. Each line says how many of the planned
weights came out at another type than in the published file: 0 means the same plan.

What this proves: the plans follow from the prices by the code in this repository. What it does not: the prices themselves, which
need the model, a large card and our private tuning text. Cascade's 14.3 GB file is not in the list, because one of its inputs
was not kept; its 18.0 GB (R), 18.9 GB and 22.6 GB files have no plan. Its 15.2, 16 and 17 GB files
are mixed from finished ones, planned by runs/cascade-sizes/casplan.py. See docs/reproduce.md."""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS, RUNS = os.path.join(HERE, "src", "wicktrim", "scripts"), os.path.join(HERE, "runs")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(RUNS, "cascade-sizes"), os.path.join(RUNS, "nemochonk-sizes"), os.path.join(RUNS, "glimmer-tuned")]
import casplan  # noqa: E402
import glimplan  # noqa: E402
import plan as nemoplan  # noqa: E402
from gguf_types import tensor_types  # noqa: E402

BITS = {"IQ2_XXS": 2.0625, "IQ2_S": 2.5625, "IQ3_XXS": 3.0625, "IQ3_S": 3.4375, "IQ4_XS": 4.25, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "Q8_0": 8.5}
QWEN = "https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF/resolve/73037308c847d9b17dfb6e7b09d579352be6da64/Qwen4-35B-A3B-"
GLIMMER = "https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF/resolve/b6abf276b2108cf7130b0170bffe8c7334250113/Muse-Glimmer-1.5-30B-"
CASCADE = "https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF/resolve/bb5667a5455da6b9e7d52880a35261f457cff77e/"
# published file, its stock file's types (they set the budget; or the budget in bytes), the published types, how much speed counts
FILES = {
    "qwen4": [
        (QWEN + "WICK-3-R-IQ3_XXS.gguf", "qwen4/types/STOCK-IQ3_XXS.txt", "qwen4/types/WICK-3-IQ3_XXS.txt", None),
        (QWEN + "WICK-4-R-IQ4_XS.gguf", "qwen4/types/STOCK-IQ4_XS.txt", "qwen4/types/WICK-4-IQ4_XS.txt", None),
        (QWEN + "WICK-4-R-Q4_K_M.gguf", "qwen4/types/STOCK-Q4_K_M.txt", "qwen4/types/WICK-4K-Q4_K_M.txt", None),
        (QWEN + "WICK-5-R-Q5_K_M.gguf", "qwen4/types/STOCK-Q5_K_M.txt", "qwen4/types/WICK-5-Q5_K_M.txt", None),
    ],
    "glimmer": [
        (GLIMMER + "WICK-3-R-IQ3_XXS.gguf", "glimmer-3bit/STOCK-IQ3_XXS.txt", "glimmer-3bit/WICK-3-R-IQ3_XXS.txt", None),
        (GLIMMER + "WICK-4-R-IQ4_XS.gguf", "glimmer-iq4xs/types/STOCK-IQ4_XS.txt", "glimmer-iq4xs/types/F4.txt", "0.008"),
        (GLIMMER + "WICK-4-R-Q4_K_M.gguf", "glimmer-4-5bit/types/STOCK-Q4_K_M.txt", "glimmer-4-5bit/types/WICK-4K-Q4_K_M.txt", None),
        (GLIMMER + "WICK-5-R-Q5_K_M.gguf", "glimmer-4-5bit/types/STOCK-Q5_K_M.txt", "glimmer-4-5bit/types/WICK-5-Q5_K_M.txt", None),
    ],
    "cascade": [
        # the 46 expert weights at MXFP4 are 339,247,104 bytes each
        (CASCADE + "Nemotron-Labs-Cascade-3-30B-A3B-WICK-M-MXFP4.gguf", 46 * 339247104, "prices/cascade/WICK-M-MXFP4.txt", None),
    ],
}

# the mixes of our finished Cascade files: published file, its name in plans.json, the size asked for in GB
MIXES = "https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF/resolve/ae4779d690bf4a19995887ce56f7d95eba0f7a70/Nemotron-Labs-Cascade-3-30B-A3B-WICK-"
SIZES = [(MIXES + "15GB-R-MXFP4.gguf", "15", 15.2), (MIXES + "16GB-R-MXFP4.gguf", "16", 16.0), (MIXES + "17GB-R-MXFP4.gguf", "17", 17.0)]

# NemoChonk: the experts get the bytes that the experts of Xylolabs' 2-bit file take
NEMO = "https://huggingface.co/MouseWurX/NemoChonk-Nano-95B-A7B-Preview-WickTrim-GGUF/resolve/fc436c5e8c7f772587b8bbf7f7d0cf0928d3367c/NemoChonk-Nano-95B-A7B-Preview-"
NEMOCHONK = [(NEMO + "WICK-2-R-IQ2_XXS.gguf", 24360517632, "nemochonk-2bit/WICK-2-IQ2_XXS.txt")]
# its bigger sizes, mixed from finished pieces: published file, its name in runs/nemochonk-sizes. The 27.3 GB file has the 29.8 GB one's experts, and the 40 GB one has every expert at IQ3_XXS
NEMO_SIZES = [(NEMO.replace("fc436c5e8c7f772587b8bbf7f7d0cf0928d3367c", "a6068640addad23cc457b432fe3ea64ccf567d88") + name, size) for name, size in (("WICK-34GB-R-IQ2_M.gguf", "34"), ("WICK-46GB-R-IQ3_M.gguf", "46"))]

# Glimmer's later files: prices put right inside the layers too. Published file, its name in runs/glimmer-tuned/glimplan.py. The first was replaced, so its link is to the
# commit that still had it. The forward tune it went through changes no types
GLIMMER_PAGE = "https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF/resolve/"
GLIMMER_LATER = [(GLIMMER_PAGE + commit + "/Muse-Glimmer-1.5-30B-" + name, size) for commit, name, size in (
    ("00b1b040453362c5fd2df5f565451151cd0c1c9f", "WICK-3-RT-IQ3_XXS.gguf", "11"),
    ("f9329afa04b7d330cee030db8390f72089220b74", "WICK-10.7GB-IQ2_XXS.gguf", "E-10"),
    ("f9329afa04b7d330cee030db8390f72089220b74", "WICK-11.5GB-IQ3_XXS.gguf", "E-11"),
    ("f9329afa04b7d330cee030db8390f72089220b74", "WICK-14.1GB-R-Q3_K_M.gguf", "14"))]


def run(script, *args):
    p = subprocess.run([sys.executable, os.path.join(SCRIPTS, script), *map(str, args)], capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"{script} stopped:\n{p.stdout}{p.stderr}")


def read_types(path):
    return {n: t.upper() for n, t in (line.split() for line in open(path))}


def read_prices(tables):
    """weight -> type -> bytes"""
    out = {}
    for path in tables:
        for line in open(path):
            name, kind, size = line.split("\t")[:3]
            out.setdefault(name, {})[kind] = int(size)
    return out


def budget(stock, sizes):
    """the bytes the stock file spends on the planned weights. A type we never priced (Q4_K) is worked out from its bits a weight"""
    return sum(sizes[n].get(stock[n]) or round(sizes[n]["Q8_0"] / 8.5 * BITS[stock[n]]) for n in sizes)


def after_rounding(prices, gain, out):
    """the prices, times the part of each type's error that our rounding leaves (measured on a sample, for the up and the down experts)"""
    left = json.load(open(gain))
    with open(out, "w") as f:
        for name, kind, size, drift in (line.split("\t") for line in open(prices)):
            f.write(f"{name}\t{kind}\t{size}\t{float(drift) * left['up' if '_up_' in name else 'down'][kind]:.6g}\n")


def plain_plan(tables, b, tmp):
    """-> weight -> type, by plain_plan.py at b bytes"""
    out, report = os.path.join(tmp, "plan.txt"), os.path.join(tmp, "plan.json")
    run("plain_plan.py", *(x for t in tables for x in ("--err", t)), "--budget-bytes", b, "--out", out, "--report", report)
    return json.load(open(report))["tensors"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--online", action="store_true", help="read the types from the published files (a few megabytes each)")
    a = ap.parse_args()
    wrong = 0
    with tempfile.TemporaryDirectory() as tmp:
        for model, files in FILES.items():
            tables = sorted(glob.glob(os.path.join(RUNS, "prices", model, "err-*.tsv")))
            if model == "glimmer":  # its raw prices ranked layers wrongly: put them on the scale of six measured layers
                run("plain_correct.py", "--err", *tables, "--kld", os.path.join(RUNS, "glimmer-3bit", "probe-kld.tsv"), "--out", tmp)
                tables = [os.path.join(tmp, os.path.basename(t)) for t in tables]
            sizes = read_prices(tables)
            for url, stock, ours, speed in files:
                ours = os.path.join(RUNS, ours)
                b = stock if isinstance(stock, int) else budget(read_types(os.path.join(RUNS, stock)), sizes)
                if speed:
                    folder = os.path.join(RUNS, "glimmer-iq4xs")
                    run("plan_speed.py", os.path.join(folder, "files.json"), os.path.join(RUNS, stock), tmp, f"plan={speed}", *tables)
                    plan = read_types(os.path.join(tmp, "plan.txt"))
                else:
                    plan = plain_plan(tables, b, tmp)
                there = {n: t.upper() for n, t in tensor_types(url).items()} if a.online else read_types(ours)
                differ = sum(plan[n].upper() != there[n] for n in sizes)
                wrong += differ
                print(f"{os.path.basename(url)}: {differ} of {len(sizes)} planned weights differ (budget {b:,} bytes)")
        for url, b, ours in NEMOCHONK:
            folder = os.path.join(RUNS, "nemochonk-2bit")
            run("plain_correct.py", "--err", os.path.join(RUNS, "prices", "nemochonk", "err-experts.tsv"), "--kld", os.path.join(folder, "probe-kld.tsv"), "--type", "IQ2_XXS", "--out", tmp)
            costs = os.path.join(tmp, "costs.tsv")
            after_rounding(os.path.join(tmp, "err-experts.tsv"), os.path.join(folder, "gain.json"), costs)
            plan = plain_plan([costs], b, tmp)
            there = {n: t.upper() for n, t in tensor_types(url).items()} if a.online else read_types(os.path.join(RUNS, ours))
            differ = sum(plan[n].upper() != there[n] for n in plan)
            wrong += differ
            print(f"{os.path.basename(url)}: {differ} of {len(plan)} planned weights differ (budget {b:,} bytes)")
    plans = glimplan.plans()
    for url, size in GLIMMER_LATER:
        there = {n: t.upper() for n, t in tensor_types(url).items()} if a.online else glimplan.used(size)
        differ = sum(t != there[n] for n, t in plans[size].items())
        wrong += differ
        print(f"{os.path.basename(url)}: {differ} of {len(plans[size])} planned weights differ (budget {glimplan.SIZES[size]:,} bytes)")
    plans = nemoplan.plans()
    for url, size in NEMO_SIZES:
        there = {n: t.upper() for n, t in tensor_types(url).items()} if a.online else nemoplan.used(size)
        differ = sum(t != there[n] for n, t in plans[size].items())
        wrong += differ
        print(f"{os.path.basename(url)}: {differ} of {len(plans[size])} planned weights differ (budget {nemoplan.SIZES[size]:,} bytes for the whole file)")
    with open(os.path.join(RUNS, "cascade-sizes", "plans.json")) as f:
        kept = json.load(f)
    for url, name, gb in SIZES:
        plan = casplan.plan(gb)[2]
        there = {n: t.upper() for n, t in tensor_types(url).items()} if a.online else {n: t for t in ("Q2_0", "IQ4_NL") for n in kept[name][t]}
        differ = sum(plan[n] != (there[n] if a.online else there.get(n, "MXFP4")) for n in plan)
        wrong += differ
        print(f"{os.path.basename(url)}: {differ} of {len(plan)} planned weights differ (budget {casplan.budget(gb):,} bytes)")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
