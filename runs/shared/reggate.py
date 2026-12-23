#!/usr/bin/env python3
"""reggate.py OUT FILES TP: which file of each size may be published. the release check (wick_budget.py gate) against the stock
file of the same size, plus KLD on code not worse than stock's. The rounded file is taken when it passes and beats the unrounded one on
wikitext-2 by more than both error margins, without being worse on code; else the unrounded one, if it passes. The speed floor is 97% of stock's
at 3 bits and 90% above; the model page gives every file's speed beside stock's. Writes OUT/release.json."""
import json, os, shutil, subprocess, sys

out, files, tp = sys.argv[1:4]
STOCK = {"3": "STOCK-IQ3_XXS", "4": "STOCK-IQ4_XS", "4K": "STOCK-Q4_K_M", "5": "STOCK-Q5_K_M"}; FLOOR = {s: "0.97" if s == "3" else os.environ.get("FLOOR_BIG", "0.90") for s in STOCK}


def rows(p):
    r = [l.rstrip("\n").split("\t") for l in open(p) if l.strip() and not l.startswith("#")] if os.path.exists(p) else []
    return {f[0]: (float(f[1]), float(f[2])) for f in r}, {f[0]: "\t".join(f[1:]) for f in r}


wiki, raw = rows(os.path.join(out, "kld", "kld.tsv")); code, _ = rows(os.path.join(out, "kld-code", "kld.tsv"))
not_worse = lambda a, b: a in code and b in code and code[a][0] <= code[b][0] + code[a][1] + code[b][1]


def verdict(n, s):
    if n not in wiki or STOCK[s] not in wiki: return "not measured", ""
    d = os.path.join(out, f"gate-{n}"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); names = {n: "WICK-3", STOCK[s]: "STOCK-IQ3_XXS"}  # the gate knows size 3; every size goes through it under those names
    with open(os.path.join(d, "kld.tsv"), "w") as f: f.writelines(f"{b}\t{raw[a]}\n" for a, b in names.items())
    for a, b in names.items():
        os.symlink(os.path.join(files, a + ".gguf"), os.path.join(d, b + ".gguf"))
        for x, y in (("bench-", ".csv"), ("complete-", ".txt")):
            if os.path.exists(os.path.join(out, x + a + y)): shutil.copy(os.path.join(out, x + a + y), os.path.join(d, x + b + y))
    # with no speed or answers measured the gate would let a file by: they have to be there
    if not all(os.path.exists(os.path.join(d, f"{x}WICK-3{y}")) for x, y in (("bench-", ".csv"), ("complete-", ".txt"))): return "not measured", "no speed or answers"
    g = subprocess.run([sys.executable, os.path.join(tp, "wick_budget.py"), "gate", "--kld", os.path.join(d, "kld.tsv"), "--sizes", "3", "--keep", d, "--bench", d, "--complete", d,
                        "--speed-floor", FLOOR[s]], capture_output=True, text=True).stdout.strip().split("\t")
    for f in os.listdir(d):
        if f.endswith(".gguf"): os.remove(os.path.join(d, f))
    v = g[1] if len(g) > 4 else "fail"
    if v == "pass" and not not_worse(n, STOCK[s]): v = "worse on code"
    return v, g[-1]


rel = {}
for s in STOCK:
    if not {f"R-{s}", f"WICK-{s}"} & set(wiki): continue
    v = {}
    for n in (f"R-{s}", f"WICK-{s}"):
        v[n], why = verdict(n, s); print(f"{n} vs {STOCK[s]}: {v[n]}\t{why}")
    r, w = f"R-{s}", f"WICK-{s}"
    better = r in wiki and w in wiki and wiki[w][0] - wiki[r][0] > wiki[w][1] + wiki[r][1] and not_worse(r, w)
    if v[r] == "pass" and (better or v[w] != "pass"): rel[s] = r
    elif v[w] == "pass": rel[s] = w
    if s in rel: print(f"size {s}: {rel[s]} is the file to publish")
json.dump(rel, open(os.path.join(out, "release.json"), "w")); print("to publish:", " ".join(rel.values()) or "nothing")
