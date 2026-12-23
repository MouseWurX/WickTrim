#!/usr/bin/env python3
"""casmix.py takes SIZE DIR | check SIZE FILE | table OUT: the mixes of casmix.sh.

plans.json (from casplan.py) names, for each size, the expert weights taken from our 14.31 GB file (Q2_0) and from our 18.90 GB file (IQ4_NL).
Every other one comes from the 17.98 GB file (MXFP4). "takes" prints them as gguf_mix.py's arguments, "check" reads a finished mix's types and
size, "table" prints the scores and says which mix passed."""
import csv, json, os, re, statistics, sys

what, *a = sys.argv[1:]; P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plans.json")))
if what == "takes":
    for t, f in (("Q2_0", "OURS-14"), ("IQ4_NL", "OURS-19")):
        if P[a[0]][t]: print("--take"); print(f"{a[1]}/{f}.gguf=^(" + "|".join(map(re.escape, P[a[0]][t])) + ")$")
elif what == "check":
    import gguf
    p = P[a[0]]; T = {t.name: t.tensor_type.name for t in gguf.GGUFReader(a[1]).tensors if t.name.endswith("_exps.weight")}
    bad = [n for n, t in T.items() if t != ("Q2_0" if n in p["Q2_0"] else "IQ4_NL" if n in p["IQ4_NL"] else "MXFP4")]
    if bad or len(T) != 46: sys.exit(f"casmix: {len(bad)} of {len(T)} expert matrices at the wrong type, e.g. {bad[:2]}")
    if abs(os.path.getsize(a[1]) - p["bytes"]) > 1e5: sys.exit(f"casmix: {os.path.getsize(a[1])} bytes, {p['bytes']} planned")
    print(f"{os.path.getsize(a[1]) / 1e9:.2f} GB: {len(p['Q2_0'])} at Q2_0, {46 - len(p['Q2_0']) - len(p['IQ4_NL'])} at MXFP4, {len(p['IQ4_NL'])} at IQ4_NL")
else:
    out = a[0]; W, C = [{r[0]: r for r in csv.reader(open(f"{out}/{t}/kld.tsv"), delimiter="\t") if r and r[0][0] != "#"} for t in ("kld", "kld-code")]
    ARMS = [("NETP-M", 13.85, "netprojects LayerFit Q2_0_M"), ("OURS-14", 14.31, "ours, on our page"), ("MIX-15", 15.19, "new mix"), ("NETP-L", 16.00, "netprojects LayerFit Q2_0_L"), ("MIX-16", 16.00, "new mix"), ("MIX-17", 17.00, "new mix"),
            ("XYLO-Q3", 17.04, "Xylolabs Q3_M"), ("FISKQ", 17.12, "0xref FiskQ MXFP4"), ("OURS-18", 17.98, "ours, on our page"), ("MIX-18", 17.98, "new mix")]
    v = lambda t, n: (float(t[n][1]), float(t[n][2])); ok = lambda n: n in W and n in C; res = {}
    def tps(p):
        try: return next(float(r["avg_ts"]) for r in csv.DictReader(open(p)) if int(r["n_gen"]) > 0)
        except (OSError, StopIteration): return None
    print("file        size GB  wiki KLD  same top  code KLD  same top  what")
    for n, g, w in ARMS:
        if ok(n): print(f"{n:10} {g:8.2f} {v(W, n)[0]:9.4f} {float(W[n][3]):8.1f}% {v(C, n)[0]:9.4f} {float(C[n][3]):8.1f}%  {w}" + (f", priced {P[n[4:]]['priced']:.4f} on wiki" if n.startswith("MIX") else ""))
        else: print(f"{n:10} {g:8.2f}   not scored  {w}")
    same = ok("OURS-18") and abs(v(W, "OURS-18")[0] - .052595) < .002; print("our 17.98 GB file against its score on the page (0.0526): " + ("the same test" if same else "NOT THE SAME TEST"))
    def beside(o, n):
        s = []
        for t, w in ((W, "wiki"), (C, "code")): x, y = v(t, o), v(t, n); d = y[0] - x[0]; s.append(f"{w}: " + ("level (within the margins)" if abs(d) <= x[1] + y[1] else f"ours drifts {abs(d) / y[0] * 100:.0f}% {'less' if d > 0 else 'MORE'}"))
        print(f"{o} against {n}: " + ", ".join(s)); return all("MORE" not in x for x in s) and any("less" in x for x in s)
    PAIRS = {"MIX-16": ("NETP-L",), "MIX-17": ("XYLO-Q3", "FISKQ"), "MIX-18": ("OURS-18",), "OURS-14": ("NETP-M",), "MIX-15": ("OURS-14",)}
    won = {o: [n for n in ns if ok(o) and ok(n) and beside(o, n)] for o, ns in PAIRS.items()}
    for s in P:
        n = f"MIX-{s}"; why = []
        if not ok(n): print(f"{n}: not scored"); continue
        q = [x / y for i in range(1, 6) for x, y in [(tps(f"{out}/speed{i}-{n}.csv"), tps(f"{out}/speed{i}-OURS-18.csv"))] if x and y]; r = statistics.median(q) if len(q) >= 3 else None
        k = json.load(open(f"{out}/ask-{n}.json")) if os.path.exists(f"{out}/ask-{n}.json") else None
        if float(W[n][3]) < 80: why.append("same top word under 80%")
        if len(won[n]) < len(PAIRS[n]): why.append("does not beat " + ", ".join(x for x in PAIRS[n] if x not in won[n]))
        if not k: why.append("questions not asked")
        elif k["right"] < 9 or k["looped"]: why.append(f"{k['right']} of {k['asked']} right, {k['looped']} of {k['long']} loop")
        if r is None: why.append("speed not measured")
        elif r < .97: why.append("slower than 97% of our 17.98 GB file")
        res[s] = {"verdict": "pass" if not why else "no: " + "; ".join(why), "wiki": v(W, n)[0], "code": v(C, n)[0], "top": float(W[n][3]), "speed": r, "right": k and k["right"], "looped": k and k["looped"], "bytes": P[s]["bytes"]}
        print(f"{n}: {res[s]['verdict']}" + (f"; writes {100 * r:.1f}% as fast as our 17.98 GB file" if r else "") + (f"; {k['right']} of {k['asked']} questions right, {k['looped']} of {k['long']} long replies loop" if k else ""))
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
