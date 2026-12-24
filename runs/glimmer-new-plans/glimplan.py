#!/usr/bin/env python3
"""glimplan.py: the arithmetic of glimplan.sh. KNOWN.json: each file's forecast, and the rivals' scores on the same texts.

  ends KNOWN FILE        the types of its word embeddings and output layer
  name FILE              the name it is parked under
  ppl KNOWN WHAT LOG     the full model's perplexity, beside the earlier run's
  same OUT KNOWN         did N-11 come back within 1% of its earlier score? exit 3 = no
  one OUT KNOWN FILE     forecast, measured, rivals. Exit 0 only for a new plan (E-) that beats every rival of its size on average
  report OUT KNOWN       everything once more, plans.tsv and result.json"""
import csv, json, os, re, statistics as st, sys

from glimagain import TEXTS, clear, pct, pieces, scores

GB = {"E-11": "11.5", "E-10": "10.7", "E-14": "14.1"}
avg = lambda d: st.mean(d[t] for t in TEXTS)


def rivals(known, n): return known["rivals"].get(n[2:], {}) if n[0] != "N" else {}


def one(out, known, n):
    r = scores(out)[n]; f = known["files"][n]["forecast"]
    print(f"{n} ({known['files'][n]['gb']:.2f} GB) forecast " + " ".join(f"{f[t]:.4f}" for t in TEXTS) + " measured " + " ".join(f"{r[t]:.4f}" for t in TEXTS) + ": " + ", ".join(f"{t} {pct(r[t], f[t])}" for t in TEXTS) + f"; average {avg(r):.4f}, forecast {avg(f):.4f}")
    if n == "O-11":
        b = scores(out)["N-11"]; print("  the small embeddings and output layer alone add " + ", ".join(f"{t} {r[t] - b[t]:+.4f}" + ("" if clear(pieces(out, t, n), pieces(out, t, "N-11")) else " (level)") for t in TEXTS))
    win = True
    for k, x in rivals(known, n).items():
        lev = {t: bool(x["pieces"]) and not clear(pieces(out, t, n), x["pieces"][t]) for t in TEXTS}
        print(f"  against {k} ({x['gb']:.2f} GB, average {avg(x):.4f}): average {pct(avg(r), avg(x))}; " + ", ".join(f"{t} {pct(r[t], x[t])}" + (" (level)" if lev[t] else "") for t in TEXTS)); win &= avg(r) < avg(x)
    return win and n in GB


def tps(p): return next((float(r["avg_ts"]) for r in csv.DictReader(open(p)) if int(r["n_gen"]) > 0), None) if os.path.exists(p) else None


def report(out, known):
    r = scores(out); res = {}
    with open(f"{out}/plans.tsv", "w") as h:
        h.write("file\tgb\ttext\tforecast\tmeasured\tmeasured/forecast\n")
        for n, f in known["files"].items():
            if n not in r or any(t not in r[n] for t in TEXTS): print(f"{n}: NOT SCORED"); continue
            for t in TEXTS: h.write(f"{n}\t{f['gb']:.3f}\t{t}\t{f['forecast'][t]:.5f}\t{r[n][t]:.5f}\t{r[n][t] / f['forecast'][t]:.3f}\n")
            win = one(out, known, n); k = f"{out}/stock-{n}.txt"; k = open(k).read().strip() if os.path.exists(k) else ""
            q = [a / b for a, b in ((tps(f"{out}/speed{i}-{n}.csv"), tps(f"{out}/speed{i}-{k}.csv")) for i in (1, 2, 3)) if a and b]; v = st.median(q) if q else None
            a = json.load(open(f"{out}/ask-{n}.json")) if os.path.exists(f"{out}/ask-{n}.json") else None
            if win: print(f"  {n} WINS on average. " + (f"writes at {v:.0%} of {k[2:]}'s speed" if v else "speed not measured") + ", " + (f"{a['right']} of 10 questions, {a['looped']} of 4 long replies loop" if a else "questions not asked"))
            elif n in GB: print(f"  {n} DOES NOT WIN: point people to the better file at this size")
            res[n] = {"gb": f["gb"], "forecast": f["forecast"], "measured": r[n], "beats_rivals": win if n in GB else None, "speed": v, "ask": a and [a["right"], a["looped"]]}
    m = [r[n][t] / known["files"][n]["forecast"][t] for n in GB if n in r for t in TEXTS if t in r[n]]
    if m: print(f"how hopeful the planner was: its new plans drift {st.median(m):.2f} times their forecast (median)")
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    what, *a = sys.argv[1:]; K = json.load(open(a[1 if what in ("same", "one", "report") else 0])) if what != "name" else None
    if what == "ends": print(K["files"][a[1]]["emb"], K["files"][a[1]]["out"])
    elif what == "name": print(f"glimmer-{GB[a[0]]}gb-plan2")
    elif what == "ppl":
        v = float(re.findall(r"Final estimate: PPL = ([\d.]+)", open(a[2], errors="replace").read())[-1]); w = K["known"]["imatrix_ppl"] if a[1] == "imatrix" else K["known"]["ppl"][a[1]]; print(f"the full model on {a[1]}: perplexity {v:.4f}, was {w:.4f}" + ("" if abs(v / w - 1) < .005 else ": NOT THE SAME"))
    elif what == "same":
        r = scores(a[0])["N-11"]; k = K["known"]["N-11"]; ok = all(abs(r[t] / k[t] - 1) < .01 for t in TEXTS); print("the plan as it was: " + ", ".join(f"{t} {r[t]:.4f} was {k[t]:.4f}" for t in TEXTS) + (": the same test" if ok else ": NOT THE SAME TEST")); sys.exit(0 if ok else 3)
    elif what == "one": sys.exit(0 if one(a[0], K, a[2]) else 3)
    elif what == "report": report(a[0], K)
    else: sys.exit(f"glimplan: {what}?")
