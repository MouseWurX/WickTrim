#!/usr/bin/env python3
"""cassizereport.py types FILE.gguf TYPE N        N expert tensors at TYPE, everything else Q8_0 or left as it was; exits 1 if not
cassizereport.py gate OUT FILES SIZE...        each rounded file R-SIZE against STOCK-SIZE (same types, llama.cpp's rounding): OUT/sizes.json for
                                               cassizepublish.py. Bar: a clear KLD gain, no worse on code, 97% of stock's speed, answers as well"""
import collections, csv, hashlib, json, os, statistics, sys

what, out, d, *more = sys.argv[1:]
if what == "types":
    import gguf
    T = gguf.GGUFReader(out).tensors; ex = [t.tensor_type.name for t in T if "_exps." in t.name]; rest = collections.Counter(t.tensor_type.name for t in T if "_exps." not in t.name)
    print(f"{os.path.basename(out)}: {os.path.getsize(out)} bytes, {len(ex)} expert tensors {dict(collections.Counter(ex))}, the rest {dict(rest)}")
    sys.exit(0 if ex == [d] * int(more[0]) and set(rest) <= {"Q8_0", "F32", "F16", "BF16"} else "cassizereport: not the types this kit asked for")

TYPE = {"18": "MXFP4", "23": "Q5_0"}
def tsv(p): return {r[0]: r for r in csv.reader(open(p), delimiter="\t") if r and r[0][0] != "#"}
def speed(f): return next(float(r["avg_ts"]) for r in csv.DictReader(open(f"{out}/{f}.csv")) if r.get("n_gen") not in (None, "0"))
W, C = tsv(f"{out}/kld/kld.tsv"), tsv(f"{out}/kld-code/kld.tsv"); files = {}
for s in more:
    R, S = f"R-{s}", f"STOCK-{s}"; v = {}
    for n in (R, S):
        a = json.load(open(f"{out}/ask-{n}.json"))
        v[n] = dict(zip(("wiki", "wiki_pm", "top", "code", "code_pm"), [float(x) for x in (W[n][1], W[n][2], W[n][3], C[n][1], C[n][2])]), **{k: a[k] for k in ("right", "asked", "looped", "long")})
    r, t = v[R], v[S]; A, B = ([speed(f"gate{i}-{n}") for i in range(1, 8)] for n in (R, S)); each = sorted(x / y for x, y in zip(A, B)); ratio = statistics.median(each)
    t["tps"] = statistics.median(B); r["tps"] = ratio * t["tps"]   # the two numbers on the card keep the measured ratio
    p = [l.split("\t")[-1].lower() for l in open(f"{out}/complete-{R}.txt")]; why = []
    if r["wiki"] >= t["wiki"] - r["wiki_pm"] - t["wiki_pm"]: why.append("no clear gain on wikitext-2")
    if r["code"] > t["code"] + r["code_pm"] + t["code_pm"]: why.append("worse on code")
    if r["top"] < 80: why.append("same top word under 80%")
    if ratio < 0.97: why.append(f"writes {100 * ratio:.1f}% as fast as stock")
    if not (len(p) == 2 and "paris" in p[0] and ("four" in p[1] or "4" in p[1])): why.append("a sanity prompt is wrong")
    if r["right"] < max(t["right"] - 1, 8): why.append(f"{r['right']} of {r['asked']} questions right, stock {t['right']}")
    if r["looped"] > t["looped"]: why.append("loops more than stock")
    size = [os.path.getsize(f"{d}/{n}.gguf") for n in (R, S)]
    if size[0] != size[1]: why.append("not the size of the stock file")
    h = hashlib.sha256()
    with open(f"{d}/{R}.gguf", "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    files[s] = {"name": f"Nemotron-Labs-Cascade-3-30B-A3B-WICK-{s}GB-R-{TYPE[s]}.gguf", "type": TYPE[s], "verdict": "pass" if not why else "no: " + "; ".join(why), "ratio": ratio, "sha256": h.hexdigest(), "gb": size[0] / 1e9, "ours": r, "stock": t}
    for n, x in ((f"{TYPE[s]} rounded", r), (f"{TYPE[s]} stock", t)): print(f"{n:15} wiki {x['wiki']:.4f}  code {x['code']:.4f}  same top {x['top']:.1f}%  {x['tps']:.1f} t/s  {x['right']} of {x['asked']} right, {x['looped']} of {x['long']} loop")
    print("write speed against stock, round by round: " + " ".join(f"{100 * x:.1f}%" for x in each) + f"; the middle one is {100 * ratio:.1f}%")
    print(f"size {s}: {files[s]['verdict']}; wiki KLD {100 * (1 - r['wiki'] / t['wiki']):.0f}% under stock's, code {100 * (1 - r['code'] / t['code']):.0f}%")
json.dump({"files": files, "card": open(f"{out}/gpu.txt").read().split(",")[0].replace("NVIDIA ", "").strip()}, open(f"{out}/sizes.json", "w"), indent=1)
