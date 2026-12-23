#!/usr/bin/env python3
"""midreport.py control OUT | table OUT KIT (Dec 23 2026): the four sizes beside stock and the GSQ-RCO files, and OUT/result.json for midpublish.py.
A size passes when it beats the stock file of about its size with the same joining matrices on wikitext-2 by more than both margins and is not worse on
code, picks the full model's top word at least 80% of the time, gets 9 of 10 questions right with no looping reply, and writes at least 97% as fast as stock."""
import csv, json, os, statistics, sys

what, out = sys.argv[1:3]; STOCK = {"24": "IQ2_M", "25": "Q2_K", "27": "IQ3_S", "29": "Q3_K_M"}
def tsv(p): return {r[0]: r[1:] for r in csv.reader(open(p), delimiter="\t") if r and r[0][0] != "#"} if os.path.exists(p) else {}
W, C = tsv(f"{out}/kld/kld.tsv"), tsv(f"{out}/kld-code/kld.tsv")
def num(n): return dict(zip(("wiki", "wiki_pm", "top", "code", "code_pm", "code_top"), map(float, (*W[n][:3], *C[n][:3])))) if n in W and n in C else None


if what == "control":
    v = num("PAGE-3"); ok = v and abs(v["wiki"] - .1097) < .003 and abs(v["code"] - .1342) < .004
    print(f"control: our 3-bit file scores {v['wiki']:.4f} / {v['code']:.4f}; 0.1097 / 0.1342 on its page: {'the same test' if ok else 'NOT THE SAME TEST'}"); sys.exit(0 if ok else 1)

# scored Dec 22 on an A100 by q4gsq-kit: same texts, engine and word table. On the card = without word table, token embeddings and draft layer
KNOWN = {"ISTA-Q2_K_XL": (12.96, .154268, .165178), "XYLO-Q2_K_XL": (13.56, .139533, .147394), "ISTA-Q3_K_XL": (17.27, .069672, .082786)}
CARD = {"ISTA-IQ2_S": 11.89, "XYLO-IQ2_S": 12.48, "ISTA-IQ3_S": 15.11, "XYLO-IQ3_S": 15.71}; BESIDE = {"24": "IQ2_S", "25": "Q2_K_XL", "27": "IQ3_S", "29": "Q3_K_XL"}
Z = tsv(f"{out}/sizes.tsv"); plan = json.load(open(f"{sys.argv[3]}/plans/plan.json")); beats = lambda a, b: a["wiki"] < b["wiki"] - a["wiki_pm"] - b["wiki_pm"] and a["code"] <= b["code"] + a["code_pm"] + b["code_pm"]


def tps(p):
    try: return next(float(r["avg_ts"]) for r in csv.DictReader(open(p)) if r.get("n_gen") not in (None, "0"))
    except (OSError, StopIteration): return None


def asked(n):
    p = f"{out}/ask-{n}.json"
    return {k: v for k, v in json.load(open(p)).items() if k in ("right", "asked", "looped", "long")} if os.path.exists(p) else None


R = {"card": open(f"{out}/gpu.txt").read().split(",")[0].replace("NVIDIA ", "").strip(), "sizes": {}, "rivals": {}}
print("file                       download GB  on card GB   wiki KLD   code KLD  same top   questions   long replies that loop")
for s in ("24", "25", "27", "29"):
    o, k = num(f"OURS-{s}"), num(f"STOCK-{s}"); a = asked(f"OURS-{s}"); why = []
    sp = [x / y for i in range(1, 6) for x, y in [(tps(f"{out}/speed{i}-OURS-{s}.csv"), tps(f"{out}/speed{i}-STOCK-{s}.csv"))] if x and y]; ratio = statistics.median(sp) if len(sp) >= 3 else None
    for lab, v, n in ((f"OURS-{s}", o, a), (f"stock {STOCK[s]}, joined", k, asked(f"STOCK-{s}"))):
        z = Z.get(f"{'OURS' if v is o else 'STOCK'}-{s}")
        if v and z: print(f"{lab:26} {float(z[0]):10.2f} {float(z[2]):11.2f}  {v['wiki']:9.4f}  {v['code']:9.4f}  {v['top']:7.1f}%   " + (f"{n['right']} of {n['asked']}     {n['looped']} of {n['long']}" if n else "-"))
    if not o: why.append("not scored")
    else:
        if not k: why.append("stock was not scored")
        elif not beats(o, k): why.append("does not beat stock")
        if o["top"] < 80: why.append(f"picks the full model's top word {o['top']:.1f}% of the time, under 80%")
    if not a: why.append("the questions did not run")
    elif a["right"] < 9 or a["looped"]: why.append(f"{a['right']} of {a['asked']} questions right, {a['looped']} of {a['long']} long replies loop")
    if ratio is None: why.append("speed was not measured")
    elif ratio < .97: why.append(f"writes {100 * ratio:.1f}% as fast as stock, under 97%")
    verdict = "pass" if not why else "no: " + "; ".join(why)
    print(f"  size {s}: {verdict}" + (f"; writes {100 * ratio:.1f}% as fast as stock (middle of {len(sp)})" if ratio else ""))
    R["sizes"][s] = {"verdict": verdict, "ours": o, "stock": k, "stock_type": STOCK[s], "ratio": ratio, "tps": tps(f"{out}/speed1-OURS-{s}.csv"), "ask": a, "gb": list(map(float, Z.get(f"OURS-{s}", (0, 0, 0)))), "stock_gb": list(map(float, Z.get(f"STOCK-{s}", (0, 0, 0)))), "priced": plan[s]["drift"]}
print("\nwith one word table (ISTA DASLab's, 8 bits), on wiki and code")
for s in ("24", "25", "27", "29"):
    t = num(f"OURS-{s}-T8"); L = []; R["sizes"][s]["t8"] = t
    for who in ("ISTA", "XYLO"):
        n = f"{who}-{BESIDE[s]}"; v = num(n if who == "ISTA" else n + "-T8")
        if v: v = {"card": CARD[n], "wiki": v["wiki"], "code": v["code"]}
        elif n in KNOWN: v = dict(zip(("card", "wiki", "code"), KNOWN[n]))
        if v: R["rivals"][n] = v; L.append((n, v))
    if t and s in R["sizes"]: print(f"  OURS-{s:20} {R['sizes'][s]['gb'][2]:6.2f} GB on the card   {t['wiki']:.4f}   {t['code']:.4f}")
    for n, v in L: print(f"  {n:25} {v['card']:6.2f} GB on the card   {v['wiki']:.4f}   {v['code']:.4f}" + (f"   ours drifts {100 * (t['wiki'] / v['wiki'] - 1):+.0f}% on wiki, {100 * (t['code'] / v['code'] - 1):+.0f}% on code" if t else ""))
b = num("BEFORE-24")
if b: print(f"the smallest file before our rounding: {b['wiki']:.4f} / {b['code']:.4f}, same top word {b['top']:.1f}%"); R["before24"] = b
json.dump(R, open(f"{out}/result.json", "w"), indent=1)
