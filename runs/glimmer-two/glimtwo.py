#!/usr/bin/env python3
"""glimtwo.py: the arithmetic of glimtwo.sh. KNOWN.json: the two public files' scores and pieces on the same texts, and the other makers'.

  ppl KNOWN TEXT LOG         the full model's perplexity, beside the earlier run's
  gate OUT KNOWN NAME SIZE   NAME against the public file of SIZE (11 or 10). Exit 3: not clearly less drift on average, or clearly more on some text
  best OUT NAME...           the NAME with the least drift, the three texts counted alike
  split LINES11 LINES10      three regexes: matrices of the same type in both plans, then the two halves (by weights) of the others
  need OUT                   seconds the smaller size will take, by what the bigger one took
  report OUT KNOWN NAME...   the better files against the public ones and every other maker's, result.json"""
import json, os, re, statistics as st, sys

from glimagain import TEXTS, clear, lines, pct, pieces, scores

avg = lambda d: st.mean(d[t] for t in TEXTS); whole = lambda p: [st.mean(v) for v in zip(*(p[t] for t in TEXTS))]
SHAPE = {"ffn_down": 3, "ffn_up": 3, "ffn_gate": 3}


def against(out, n, x):
    r = scores(out)[n]; p = {t: pieces(out, t, n) for t in TEXTS}; q = x.get("pieces") or {}; ok = all(q.get(t) for t in TEXTS)
    lev = {t: ok and not clear(p[t], q[t]) for t in TEXTS}; sure = ok and clear(whole(p), whole(q))
    return r, lev, sure, f"average {avg(r):.4f} against {avg(x):.4f}, {pct(avg(r), avg(x))}" + ("" if sure else " (level)" if ok else "") + "; " + ", ".join(f"{t} {pct(r[t], x[t])}" + (" (level)" if lev[t] else "") for t in TEXTS)


def gate(out, known, n, s):
    r, lev, sure, words = against(out, n, known[s]); worse = [t for t in TEXTS if r[t] > known[s][t] and not lev[t]]; good = sure and avg(r) < avg(known[s]) and not worse
    print(f"{n} against the public file: {words}: " + ("GO ON" if good else "NOT CLEARLY BETTER" + (f", more drift on {', '.join(worse)}" if worse else ""))); return good


def split(a, b):
    A, B = lines(a), lines(b); same = [n for n in B if A.get(n) == B[n]]; other = sorted((n for n in B if A.get(n) != B[n]), key=lambda n: -SHAPE.get(n.split(".")[2], 1)); H = ([], []); W = [0, 0]
    for n in other: h = W[1] < W[0]; H[h].append(n); W[h] += SHAPE.get(n.split(".")[2], 1)
    rx = lambda L: "^(" + "|".join(re.escape(n) for n in L) + ")$"
    for L in (same, *H): print(rx(L))


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "split": split(*a)
    elif what == "best": R = scores(a[0]); print(min(a[1:], key=lambda n: avg(R[n])))
    elif what == "need":
        t = [float(m[1]) * 60 for m in re.finditer(r"BUDGET: (?:quarter|rest) took ([\d.]+) min", open(f"{a[0]}/budget.txt").read())]; print(int(sum(t) * .52) if t else 2100)
    elif what == "ppl":
        K = json.load(open(a[0])); v = float(re.findall(r"Final estimate: PPL = ([\d.]+)", open(a[2], errors="replace").read())[-1]); w = K["known"]["ppl"][a[1]]; ok = abs(v / w - 1) < .005; print(f"the full model on {a[1]}: perplexity {v:.4f}, was {w:.4f}" + ("" if ok else ": NOT THE SAME")); sys.exit(0 if ok else 3)
    elif what == "gate": sys.exit(0 if gate(a[0], json.load(open(a[1])), a[2], a[3]) else 3)
    elif what == "report":
        K = json.load(open(a[1])); R = scores(a[0]); res = {}
        for n in sorted(a[2:], key=lambda n: n[2:], reverse=True):
            s = n[2:]
            ok = gate(a[0], K, n, s); res[n] = {"better_than_public": ok, "scores": R[n]}
            for k, x in K["rivals"][s].items(): print(f"  against {k} ({x['gb']:.2f} GB): {against(a[0], n, x)[3]}")
        res["all"] = R; json.dump(res, open(f"{a[0]}/result.json", "w"), indent=1)
    else: sys.exit(f"glimtwo: {what}?")
