#!/usr/bin/env python3
"""glimlen.py: the arithmetic of glimlen.sh. KNOWN.json: the four files' earlier scores on the same texts.

  ppl KNOWN TEXT LOG     the full model's perplexity, beside the earlier run's
  same OUT KNOWN         do O11 and O14 come back within 1% of their earlier scores?
  alike A B              are the two files the same names, shapes, types and size?
  one OUT KNOWN FILE     a changed file against itself before, piece by piece
  won OUT KNOWN          the one to save of each start file: clearly less drift on average, clearly more on no text
  name FILE              the name it is parked under
  report OUT KNOWN       everything once more, and result.json"""
import json, os, re, statistics as st, sys

from glimagain import TEXTS, clear, pct, pieces, scores

NAME = {"O11": "11.5gb-old-text", "O14": "14.1gb", "B11": "11.5gb-plan2-our-matrix", "B10": "10.7gb-plan2-our-matrix"}
ALL = ("O11-plain", "O11-full", "O14-plain", "O14-full", "B11-full", "B10-full")
avg = lambda d: st.mean(d[t] for t in TEXTS)


def before(out, known, b):
    k = known["base"][b]
    return (k, k["pieces"]) if k["pieces"] else (scores(out)[b], {t: pieces(out, t, b) for t in TEXTS})


def test(out, known, n):
    r = scores(out).get(n, {})
    if any(t not in r for t in TEXTS): return None
    b, q = before(out, known, n[:3]); p = {t: pieces(out, t, n) for t in TEXTS}
    level = {t: not clear(p[t], q[t]) for t in TEXTS}; whole = lambda x: [st.mean(v) for v in zip(*(x[t] for t in TEXTS))]
    good = avg(r) < avg(b) and clear(whole(p), whole(q)); worse = [t for t in TEXTS if r[t] > b[t] and not level[t]]
    return r, b, level, good, worse


def one(out, known, n):
    x = test(out, known, n)
    if not x: print(f"{n}: NOT SCORED"); return False
    r, b, level, good, worse = x
    print(f"{n} against {n[:3]} as it was: average {avg(r):.4f}, was {avg(b):.4f}, {pct(avg(r), avg(b))}" + ("" if clear_avg(out, known, n) else " (level)") + "; " + ", ".join(f"{t} {pct(r[t], b[t])}" + (" (level)" if level[t] else "") for t in TEXTS) + (": BETTER" if good and not worse else ": not better"))
    return good and not worse


def clear_avg(out, known, n):
    q = before(out, known, n[:3])[1]; p = {t: pieces(out, t, n) for t in TEXTS}
    return clear(*([st.mean(v) for v in zip(*(x[t] for t in TEXTS))] for x in (p, q)))


def won(out, known):
    best = {}
    for n in ALL:
        x = test(out, known, n)
        if x and x[3] and not x[4] and (n[:3] not in best or avg(x[0]) < best[n[:3]][0]): best[n[:3]] = (avg(x[0]), n)
    return [n for _, n in best.values()]


def alike(a, b):
    import gguf
    A, B = (gguf.GGUFReader(x).tensors for x in (a, b)); f = lambda T: [(t.name, tuple(map(int, t.shape)), t.tensor_type.name, int(t.data_offset)) for t in T]
    same = f(A) == f(B) and os.path.getsize(a) == os.path.getsize(b); print(f"{os.path.basename(b)}: {os.path.getsize(b)} bytes, {len(B)} tensors, " + ("types and size as before" if same else "NOT the same types or size")); return same


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "alike": sys.exit(0 if alike(*a) else 3)
    if what == "name": print(f"glimmer-{NAME[a[0][:3]]}-length-{a[0][4:]}"); sys.exit()
    K = json.load(open(a[0 if what == "ppl" else 1]))
    if what == "ppl":
        v = float(re.findall(r"Final estimate: PPL = ([\d.]+)", open(a[2], errors="replace").read())[-1]); w = K["known"]["ppl"][a[1]]; ok = abs(v / w - 1) < .005; print(f"the full model on {a[1]}: perplexity {v:.4f}, was {w:.4f}" + ("" if ok else ": NOT THE SAME")); sys.exit(0 if ok else 3)
    if what == "same":
        r = scores(a[0]); bad = [f"{n} {t}" for n in ("O11", "O14") for t in TEXTS if abs(r[n][t] / K["base"][n][t] - 1) > .01]; print("O11 and O14 come back at their earlier scores" if not bad else "NOT THE SAME: " + ", ".join(bad)); sys.exit(3 if bad else 0)
    if what == "one": one(a[0], K, a[2])
    elif what == "won": print(*won(a[0], K))
    elif what == "report":
        r = scores(a[0]); res = {n: {"beats_itself": one(a[0], K, n), "measured": r.get(n)} for n in ALL}; o = K["ordinary11"]
        for n in ("O11", "O11-plain", "O11-full"):
            if len(r.get(n, {})) == 3: print(f"{n} against ordinary rounding of the same plan and matrix: average {pct(avg(r[n]), avg(o))}; " + ", ".join(f"{t} {pct(r[n][t], o[t])}" for t in TEXTS))
        json.dump({**res, "before": {n: r.get(n) for n in ("O11", "O14")}, "save": won(a[0], K)}, open(f"{a[0]}/result.json", "w"), indent=1)
    else: sys.exit(f"glimlen: {what}?")
