#!/usr/bin/env python3
"""fastreport.py pick OUT TYPES_DIR MIN_RATIO   from time1..3-*.csv: the first mix (they are in order of planned drift, least first) that keeps
                                              MIN_RATIO of stock's write speed, else stock's own types; its name goes in OUT/pick.txt
fastreport.py gate OUT FILES PICK            the rounded file against stock: OUT/fast.json for fastpublish.py. Bar: 88% of stock's
                                              speed for this one file; elsewhere 97% is required"""
import csv, hashlib, json, os, statistics, sys

what, out, d, last = sys.argv[1:]; ST = "STOCK-IQ4_XS"


def speed(f): return next(float(r["avg_ts"]) for r in csv.DictReader(open(f"{out}/{f}.csv")) if r.get("n_gen") not in (None, "0"))
def tsv(p): return {r[0]: r for r in csv.reader(open(p), delimiter="\t") if r and r[0][0] != "#"}


if what == "pick":
    names = [n[:-4] for n in sorted(os.listdir(d)) if n != ST + ".txt"]; T = lambda n: [speed(f"time{i}-{n}") for i in (1, 2, 3)]
    v = {n: statistics.median(T(n)) for n in [ST] + names}
    kept = lambda n: sum(l.split()[1] == "iq4_xs" for l in open(f"{d}/{n}.txt")) / 416
    for n in [ST] + names: print(f"{n:13} {v[n]:6.2f} t/s  {100 * v[n] / v[ST]:6.1f}% of stock   {' '.join(f'{x:.2f}' for x in T(n))}   {100 * min(1, kept(n)):.0f}% of the tensors at IQ4_XS")
    p = next((n for n in names if v[n] >= float(last) * v[ST]), ST); open(f"{out}/pick.txt", "w").write(p)
    print(f"pick: {p}" + ("" if p != ST else ": no mix is fast enough, so stock's own types get our rounding")); sys.exit()

W, C = tsv(f"{out}/kld/kld.tsv"), tsv(f"{out}/kld-code/kld.tsv")
def num(n): return dict(zip(("wiki", "wiki_pm", "top", "code", "code_pm"), [float(x) for x in (W[n][1], W[n][2], W[n][3], C[n][1], C[n][2])]), tps=speed(f"bench-{n}"))
r, s, p = num("R-4"), num(ST), num(last); why = []
A, B = ([speed(f"gate{i}-{n}") for i in range(1, 8)] for n in ("R-4", ST)); each = sorted(x / y for x, y in zip(A, B)); ratio = statistics.median(each)
s["tps"] = statistics.median(B); r["tps"] = ratio * s["tps"]   # the two numbers on the card keep the measured ratio
print("write speed against stock, round by round: " + " ".join(f"{100 * x:.1f}%" for x in each) + f"; the middle one is {100 * ratio:.1f}%")
a = [l.split("\t")[-1].lower() for l in open(f"{out}/complete-R-4.txt")]
if r["wiki"] >= s["wiki"] - r["wiki_pm"] - s["wiki_pm"]: why.append("no clear gain on wikitext-2")
if r["code"] > s["code"] + r["code_pm"] + s["code_pm"]: why.append("worse on code")
if ratio < 0.88: why.append(f"writes {100 * ratio:.1f}% as fast as stock")
if not (len(a) == 2 and "paris" in a[0] and ("four" in a[1] or "4" in a[1])): why.append("a sanity prompt is wrong")
size = {n: os.path.getsize(f"{d}/{n}.gguf") for n in ("R-4", ST)}
if size["R-4"] > size[ST] * 1.001: why.append("bigger than stock")
h = hashlib.sha256()
with open(f"{d}/R-4.gguf", "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
json.dump({"verdict": "pass" if not why else "; ".join(why), "ratio": ratio, "sha256": h.hexdigest(), "gb": size["R-4"] / 1e9, "ours": r, "plain": p if last != ST else None, "stock": s,
           "card": open(f"{out}/gpu.txt").read().split(",")[0].replace("NVIDIA ", "").strip()}, open(f"{out}/fast.json", "w"), indent=1)
for n, v in (("rounded", r), ("same types, ordinary rounding", p), ("stock", s)): print(f"{n:30} wiki {v['wiki']:.4f}  code {v['code']:.4f}  same top {v['top']:.1f}%  {v['tps']:.1f} t/s")
print(f"gate: {'pass' if not why else 'no: ' + '; '.join(why)}; wiki KLD {100 * (1 - r['wiki'] / s['wiki']):.0f}% under stock's, writes {100 * ratio:.1f}% as fast")
