#!/usr/bin/env python3
"""stretchreport.py one OUT NAME             NAME-S (stretched) against NAME, piece by piece. Exit 0: clearly less drift on average and clearly more on no text
stretchreport.py same OUT KNOWN MODEL NAME   does NAME come back at its earlier score? If not, only the comparisons made in this run count
stretchreport.py report OUT KNOWN MODEL      every pair, then the best public files near each size. Writes OUT/result.json"""
import json, os, statistics as st, sys

from glimagain import clear, pct, pieces, scores

what, out, *a = sys.argv[1:]; T = open(f"{out}/texts.txt").read().split(); R = scores(out, T); avg = lambda d: st.mean(d[t] for t in T)
P = lambda n: {t: pieces(out, t, n) for t in T}; whole = lambda x: [st.mean(v) for v in zip(*x.values())]


def one(n):
    r, b = R.get(n + "-S", {}), R.get(n, {})
    if any(t not in r or t not in b for t in T): print(f"{n}: NOT SCORED"); return None
    p, q = P(n + "-S"), P(n); lev = {t: not clear(p[t], q[t]) for t in T}; sure = clear(whole(p), whole(q)); worse = [t for t in T if r[t] > b[t] and not lev[t]]; good = avg(r) < avg(b) and sure and not worse
    print(f"{n} stretched: average {avg(r):.4f}, was {avg(b):.4f}, {pct(avg(r), avg(b))}" + ("" if sure else " (level)") + "; " + ", ".join(f"{t} {pct(r[t], b[t])}" + (" (level)" if lev[t] else "") for t in T) + (": BETTER" if good else ": not better")); return good


if what == "one": sys.exit(0 if one(a[0]) else 3)
K = json.load(open(a[0]))[a[1]]
if what == "same":
    n = a[2]; bad = [t for t in T if abs(R[n][t] / K[n][t] - 1) > .01]; print(f"{n} comes back at its earlier scores" if not bad else f"NOTE: {n} does not come back at its earlier score on {', '.join(bad)}: don't compare this run with other makers' numbers")
else:
    names = [l.split()[0] for l in open(f"{out}/files.txt")]; res = {n: {"better": one(n), "before": R.get(n), "after": R.get(n + "-S")} for n in names}
    for n in names:
        x = R.get(n + "-S", {}); near = sorted((v for k, v in K.items() if v["who"] != "ours" and n in K and abs(v["gb"] / K[n]["gb"] - 1) < .08 and all(t in v for t in T)), key=avg)[:3]
        if len(x) == len(T) and near: print(f"{n} ({K[n]['gb']:.2f} GB) stretched, against others within 8% of its size: " + "; ".join(f"{k} {v['gb']:.2f} GB " + ", ".join(f"{t} {pct(x[t], v[t])}" for t in T) for k, v in K.items() if v in near))
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
