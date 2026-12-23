#!/usr/bin/env python3
"""nemoreport.py OUT FILES_DIR RELEASE_NAME: the numbers, against the ordinary file, Xylolabs' and Unsloth's 2-bit files (theirs measured Dec 22 on the same texts, nanoriv-kit), and the verdict"""
import csv, glob, hashlib, json, os, statistics, sys

out, d, name = sys.argv[1:4]; N = {}
for t, w in (("kld", "wiki"), ("kld-code", "code"), ("kld-jobs", "jobs")):
    p = f"{out}/{t}/kld.tsv"
    for r in csv.reader(open(p), delimiter="\t") if os.path.exists(p) else ():
        if r and r[0][0] != "#" and not r[0].startswith("PROBE"): N.setdefault(r[0], {})[w] = {"kld": float(r[1]), "pm": float(r[2]), "top": float(r[3] or 0)}
RIV = {"Xylolabs GSQ-RCO IQ2_XXS": {"gb": 28.21, "wiki": {"kld": .107292, "top": 87.250}, "code": {"kld": .310024, "top": 87.769}}, "Unsloth UD-IQ2_XXS": {"gb": 26.8, "wiki": {"kld": .241818, "top": 81.0}, "code": {"kld": .187878, "top": 91.025}}}
def tps(p): return next((float(r["avg_ts"]) for r in csv.DictReader(open(p)) if int(r["n_gen"]) > 0), None)
two = [(f"{out}/speed{i}-WICK-R.csv", f"{out}/speed{i}-STOCK.csv") for i in range(1, 8)]; q = [tps(a) / tps(b) for a, b in two if os.path.exists(a) and os.path.exists(b)]
speed = {"rounds": len(q), "ratio": statistics.median(q) if q else None}
for n in ("WICK-R", "STOCK"): v = [tps(p) for p in glob.glob(f"{out}/speed*-{n}.csv")]; speed[n] = statistics.median(v) if v else None
gb = {n: os.path.getsize(f"{d}/{n}.gguf") / 1e9 for n in ("WICK-R", "PLAN", "STOCK") if os.path.exists(f"{d}/{n}.gguf")}
print("file                         size GB  wiki KLD  top word   code KLD  top word   held-out jobs KLD")
for n, v in [*((n, {**N[n], "gb": gb.get(n)}) for n in ("WICK-R", "PLAN", "STOCK") if n in N), *RIV.items()]:
    c = lambda k: f"{v[k]['kld']:9.4f}  {v[k]['top']:7.1f}%" if k in v else "        -         -"
    print(f"{n:28} {v['gb'] or 0:7.2f} {c('wiki')}  {c('code')}   {v['jobs']['kld'] if 'jobs' in v else '-'}")
w = N["WICK-R"]; fast = speed["ratio"] is not None and speed["ratio"] >= .97; beat = {r: {k: 1 - w[k]["kld"] / x[k]["kld"] for k in ("wiki", "code")} for r, x in RIV.items()}
if speed["ratio"]: print(f"write speed: ours {speed['WICK-R']:.1f} t/s, the ordinary file {speed['STOCK']:.1f} t/s, middle ratio of {speed['rounds']} rounds {100 * speed['ratio']:.1f}%")
for r, x in beat.items(): print(f"against {r}: " + ", ".join(f"{abs(100 * v):.0f}% {'less' if v > 0 else 'MORE'} drift on {k}" for k, v in x.items()))
verdict = "pass" if fast and all(v > 0 for x in beat.values() for v in x.values()) and all(w[k]["kld"] < N["STOCK"][k]["kld"] for k in ("wiki", "code")) else "owner's call"
h = hashlib.sha256()
with open(f"{d}/WICK-R.gguf", "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
json.dump({"name": name, "sha256": h.hexdigest(), "bytes": os.path.getsize(f"{d}/WICK-R.gguf"), "scores": N, "rivals": RIV, "speed": speed, "gb": gb, "beat": beat, "verdict": verdict}, open(f"{out}/result.json", "w"), indent=1)
print(f"VERDICT: {verdict} (pass = 97% of the ordinary file's speed or more, and less drift than all three on both texts)")
