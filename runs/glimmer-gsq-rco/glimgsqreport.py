#!/usr/bin/env python3
"""glimgsqreport.py size NAME FILE SIZES.tsv | table OUT: the scores side by side, and our 3-bit file against the public GSQ-RCO files of its size"""
import csv, os, statistics, sys

if sys.argv[1] == "size":
    import gguf
    T = {t.name: t for t in gguf.GGUFReader(sys.argv[3]).tensors}; e, o = T["token_embd.weight"], T.get("output.weight"); n = os.path.getsize(sys.argv[3])
    keep = [r for r in open(sys.argv[4]) if not r.startswith(sys.argv[2] + "\t")] if os.path.exists(sys.argv[4]) else []
    open(sys.argv[4], "w").writelines(keep + [f"{sys.argv[2]}\t{n / 1e9:.3f}\t{(n - int(e.n_bytes)) / 1e9:.3f}\t{e.tensor_type.name}\t{o.tensor_type.name if o is not None else '-'}\n"]); sys.exit()
out = sys.argv[2]; R = [{r[0]: r for r in csv.reader(open(f"{out}/{t}/kld.tsv"), delimiter="\t") if r and r[0][0] != "#"} for t in ("kld", "kld-code")]
Z = {r[0]: r[1:] for r in csv.reader(open(f"{out}/sizes.tsv"), delimiter="\t")}; v = lambda t, n: (float(R[t][n][1]), float(R[t][n][2]))
print("file           size GB  on card GB  embeddings  head      wiki KLD  same top  code KLD  same top")
for n in sorted(Z, key=lambda n: float(Z[n][1])):
    if n in R[0] and n in R[1]: print(f"{n:13} {float(Z[n][0]):8.2f} {float(Z[n][1]):11.2f}  {Z[n][2]:10}  {Z[n][3]:8} {v(0, n)[0]:9.4f} {float(R[0][n][3]):8.1f}% {v(1, n)[0]:9.4f} {float(R[1][n][3]):8.1f}%")
a, b = v(0, "OURS-3")[0], v(1, "OURS-3")[0]
print(f"our 3-bit file: wiki {a:.4f}, code {b:.4f} here; 0.0683 and 0.0566 in glimround-kit: " + ("the same test" if abs(a - .068278) < .002 and abs(b - .056587) < .002 else "NOT THE SAME TEST, don't set these beside the page's numbers"))
for n, w in (("ISTA-IQ3_S", "ISTA DASLab IQ3_S, the same room on the card"), ("XYLO-IQ2_XS", "Xylolabs IQ2_XS, the same file size")):
    s = []
    for t, x in ((0, "wiki"), (1, "code")): d = v(t, n)[0] - v(t, "OURS-3")[0]; pm = v(t, n)[1] + v(t, "OURS-3")[1]; s.append(f"{x}: " + ("level (within the margins)" if abs(d) <= pm else f"ours drifts {abs(d) / v(t, n)[0] * 100:.0f}% {'less' if d > 0 else 'MORE'}"))
    print(f"ours against {w}: " + ", ".join(s))
def tps(p): return next(float(r["avg_ts"]) for r in csv.DictReader(open(p)) if int(r["n_gen"]) > 0)
for n in ("ISTA-IQ3_S", "XYLO-IQ2_XS"):
    q = [tps(x) / tps(y) for x, y in ((f"{out}/speed{i}-OURS-3.csv", f"{out}/speed{i}-{n}.csv") for i in range(1, 6)) if os.path.exists(x) and os.path.exists(y)]
    if q: print(f"write speed, ours against {n}: {100 * statistics.median(q):.1f}% (middle of {len(q)} rounds)")
