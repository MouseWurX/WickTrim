#!/usr/bin/env python3
"""casnlreport.py types FILE.gguf N | table OUT: the scores side by side, and how our 18 GB file stands against each public one"""
import collections, csv, os, statistics, sys

if sys.argv[1] == "types":
    import gguf
    T = gguf.GGUFReader(sys.argv[2]).tensors; ex = [t.tensor_type.name for t in T if "_exps." in t.name]; rest = collections.Counter(t.tensor_type.name for t in T if "_exps." not in t.name)
    print(f"STOCK-NL: {os.path.getsize(sys.argv[2])} bytes, {len(ex)} expert tensors {dict(collections.Counter(ex))}, the rest {dict(rest)}")
    sys.exit(0 if ex == ["IQ4_NL"] * int(sys.argv[3]) and set(rest) <= {"Q8_0", "F32", "F16", "BF16"} else "casnlreport: not the types this kit asked for")
out = sys.argv[2]; R = [{r[0]: r for r in csv.reader(open(f"{out}/{t}/kld.tsv"), delimiter="\t") if r and r[0][0] != "#"} for t in ("kld", "kld-code")]
GB = {"OURS-18": (17.98, "MXFP4, our rounding (on our page)"), "MRADER-XS": (17.97, "mradermacher i1 IQ4_XS"), "XYLO-XS": (17.94, "Xylolabs IQ4_XS"), "XYLO-NLM": (18.90, "Xylolabs IQ4_NL_M"),
      "STOCK-NL": (18.90, "IQ4_NL, llama.cpp's rounding"), "R-NL": (18.90, "IQ4_NL, our rounding")}
v = lambda t, n: (float(R[t][n][1]), float(R[t][n][2]))
print("arm        size GB  wiki KLD  same top  code KLD  same top  what")
for n, (g, w) in GB.items():
    if n in R[0] and n in R[1]: print(f"{n:10} {g:7.2f} {v(0, n)[0]:9.4f} {float(R[0][n][3]):8.1f}% {v(1, n)[0]:9.4f} {float(R[1][n][3]):8.1f}%  {w}")
a = v(0, "OURS-18")[0]; same = abs(a - .052595) < .002
print(f"our 18 GB file: wiki {a:.4f} here, 0.0526 in cassize-kit: " + ("the same test" if same else "NOT THE SAME TEST, don't set these beside cassize's numbers"))
for n in GB:
    if n != "OURS-18" and n in R[0] and n in R[1]:
        s = []
        for t, w in ((0, "wiki"), (1, "code")): d = v(t, n)[0] - v(t, "OURS-18")[0]; pm = v(t, n)[1] + v(t, "OURS-18")[1]; s.append(f"{w}: " + ("level (within the margins)" if abs(d) <= pm else f"ours drifts {abs(d) / v(t, n)[0] * 100:.0f}% {'less' if d > 0 else 'MORE'}"))
        print(f"OURS-18 against {n}: " + ", ".join(s))
def tps(p): return next(float(r["avg_ts"]) for r in csv.DictReader(open(p)) if int(r["n_gen"]) > 0)
P = [(f"{out}/speed{i}-R-NL.csv", f"{out}/speed{i}-OURS-18.csv") for i in range(1, 6)]; q = [tps(a) / tps(b) for a, b in P if os.path.exists(a) and os.path.exists(b)]
if q: print(f"write speed, IQ4_NL against MXFP4: {100 * statistics.median(q):.1f}% (middle of {len(q)} rounds; MXFP4 {statistics.median(tps(b) for _, b in P if os.path.exists(b)):.0f} t/s)")
