#!/usr/bin/env python3
"""q4gsqreport.py size NAME FILE SIZES.tsv | table OUT: our Qwen 4 files beside the public GSQ-RCO files, all with one word table"""
import csv, os, statistics, sys

if sys.argv[1] == "size":
    import gguf
    T = gguf.GGUFReader(sys.argv[3]).tensors; by = lambda f: sum(int(t.n_bytes) for t in T if f(t.name)); n = os.path.getsize(sys.argv[3]); last = max(int(t.name.split(".")[1]) for t in T if t.name.startswith("blk."))
    table = by(lambda x: x.startswith("per_layer_token_embd")); emb = by(lambda x: x == "token_embd.weight"); draft = by(lambda x: x.startswith(f"blk.{last}.")) if any(f"blk.{last}.nextn" in t.name for t in T) else 0
    keep = [r for r in open(sys.argv[4]) if not r.startswith(sys.argv[2] + "\t")] if os.path.exists(sys.argv[4]) else []
    open(sys.argv[4], "w").writelines(keep + [f"{sys.argv[2]}\t{n / 1e9:.3f}\t{(n - table) / 1e9:.3f}\t{(n - table - emb - draft) / 1e9:.3f}\n"]); sys.exit()
out = sys.argv[2]; R = [{r[0]: r for r in csv.reader(open(f"{out}/{t}/kld.tsv"), delimiter="\t") if r and r[0][0] != "#"} for t in ("kld", "kld-code")]
Z = {r[0]: r[1:] for r in csv.reader(open(f"{out}/sizes.tsv"), delimiter="\t")}; key = lambda n: n if n.startswith("ISTA") else n + "-T8"; v = lambda t, n: (float(R[t][n][1]), float(R[t][n][2]))
print("every file with the same 8-bit word table (21.76 GB, read from disk or system memory)\nfile           as published GB  without table  on card   wiki KLD  same top  code KLD  same top")
for n in sorted(Z, key=lambda n: float(Z[n][1])):
    k = key(n)
    if k in R[0] and k in R[1]: print(f"{n:14} {float(Z[n][0]):15.2f} {float(Z[n][1]):14.2f} {float(Z[n][2]):8.2f}  {v(0, k)[0]:9.4f} {float(R[0][k][3]):8.1f}% {v(1, k)[0]:9.4f} {float(R[1][k][3]):8.1f}%")
a, b = v(0, "OURS-3")[0], v(1, "OURS-3")[0]
print(f"our 3-bit file with its own table: wiki {a:.4f}, code {b:.4f} here; 0.1097 and 0.1342 in q4join-kit: " + ("the same test" if abs(a - .1097) < .003 and abs(b - .1342) < .004 else "NOT THE SAME TEST, don't set these beside the page's numbers"))
for o, them in (("OURS-3", ("ISTA-Q2_K_XL", "ISTA-Q3_K_XXS", "XYLO-Q2_K_XL", "ISTA-IQ3_XXS", "XYLO-IQ3_XXS")), ("OURS-4", ("ISTA-Q3_K_XL", "ISTA-Q4_K_S")), ("OURS-4K", ("ISTA-Q4_K_S",))):
    for n in them:
        if not all(k in R[t] for t in (0, 1) for k in (key(o), key(n))): continue
        s = []
        for t, x in ((0, "wiki"), (1, "code")): p, q = v(t, key(n)), v(t, key(o)); d = p[0] - q[0]; s.append(f"{x}: " + ("level (within the margins)" if abs(d) <= p[1] + q[1] else f"ours drifts {abs(d) / p[0] * 100:.0f}% {'less' if d > 0 else 'MORE'}"))
        print(f"{o} against {n} ({float(Z[o][2]) - float(Z[n][2]):+.2f} GB on the card): " + ", ".join(s))
def tps(p): return next(float(r["avg_ts"]) for r in csv.DictReader(open(p)) if int(r["n_gen"]) > 0)
for o, n in (("OURS-3", "ISTA-IQ3_XXS"), ("OURS-3", "ISTA-Q2_K_XL"), ("OURS-4", "ISTA-Q4_K_S")):
    q = [tps(x) / tps(y) for x, y in ((f"{out}/speed{i}-{o}.csv", f"{out}/speed{i}-{n}.csv") for i in range(1, 6)) if os.path.exists(x) and os.path.exists(y)]
    if q: print(f"write speed, {o} against {n}: {100 * statistics.median(q):.1f}% (middle of {len(q)} rounds)")
