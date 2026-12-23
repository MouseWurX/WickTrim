#!/usr/bin/env python3
"""castables.py ROUND-Q2.json OUT.tsv err-*.tsv: what each expert tensor adds in drift at rounded Q2_0 instead of MXFP4 (the first run's
tables, times what the rounding left of the Q2_0 error). The layer probes then put each layer on the scale of real KLD."""
import json, sys

left = {t["name"]: t["after"] / t["before"] for t in json.load(open(sys.argv[1]))["tensors"]}; d = {}
for p in sys.argv[3:]:
    for l in open(p):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 4 and f[1] in ("Q2_0", "MXFP4"): d.setdefault(f[0], {})[f[1]] = (int(f[2]), float(f[3]))
if set(left) != set(d) or len(d) != 46: sys.exit(f"castables: {len(left)} rounded tensors, {len(d)} in the tables, 46 wanted")
with open(sys.argv[2], "w") as o:
    for n, t in d.items():
        gain = max(t["Q2_0"][1] * left[n] - t["MXFP4"][1], t["Q2_0"][1] * left[n] * 0.05)
        o.write(f"{n}\tQ2_0\t{t['Q2_0'][0]}\t{gain:.6g}\n{n}\tMXFP4\t{t['MXFP4'][0]}\t0\n")
print(f"tables: 46 tensors; the rounding left x{min(left.values()):.2f} to x{max(left.values()):.2f} of the Q2_0 error")
