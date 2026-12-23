#!/usr/bin/env python3
"""freshreport.py OUT TEXT...: every scored file by size, and ours beside each rival within 12% of its size. Writes OUT/result.json."""
import json, os, sys

out, *texts = sys.argv[1:]
rd = lambda p: [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8") if l.strip() and l[0] != "#"] if os.path.exists(p) else []
who = {l.split()[0]: l.split()[1] for l in open(f"{out}/files.txt")}; gb = {n: int(b) / 1e9 for n, b in rd(f"{out}/sizes.tsv")}
K = {t: {r[0]: {"kld": float(r[1]), "pm": float(r[2]), "top": float(r[3])} for r in rd(f"{out}/{t}/kld.tsv")} for t in texts}
R = {n: {"who": who[n], "gb": gb[n], **{t: K[t][n] for t in texts}} for n in who if n in gb and all(n in K[t] for t in texts)}
if not R: sys.exit("no file was scored on every text")
print(f"{'file':18}{'GB':>7}" + "".join(f"{t:>12}{'+-':>8}{'top':>7}" for t in texts))
for n, r in sorted(R.items(), key=lambda x: x[1]["gb"]): print(f"{n:18}{r['gb']:7.2f}" + "".join(f"{r[t]['kld']:12.4f}{r[t]['pm']:8.4f}{r[t]['top']:7.1f}" for t in texts))
P = []
for n, r in R.items():
    for m, s in R.items():
        if r["who"] == "ours" and s["who"] != "ours" and abs(r["gb"] / s["gb"] - 1) < .12:
            c = {t: {"less": 1 - r[t]["kld"] / s[t]["kld"], "clear": abs(r[t]["kld"] - s[t]["kld"]) > 2 * (r[t]["pm"] ** 2 + s[t]["pm"] ** 2) ** .5} for t in texts}
            P.append({"ours": n, "theirs": m, "gb_more": r["gb"] - s["gb"], **c})
            print(f"{n} against {m} ({r['gb'] - s['gb']:+.2f} GB): " + ", ".join(f"{t} {abs(c[t]['less']):.0%} {'less' if c[t]['less'] > 0 else 'MORE'}{'' if c[t]['clear'] else ' (level: inside the margin)'}" for t in texts))
json.dump({"files": R, "pairs": P}, open(f"{out}/result.json", "w"), indent=1)
