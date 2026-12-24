#!/usr/bin/env python3
"""chartsreport.py check OUT NAME WAS...   does NAME, scored before, come back at the same drift (within 1%) on each text? Texts come from OUT/texts.txt
chartsreport.py OUT KNOWN.json MODEL       every file scored in this run and in the runs before it on the same test, by size. Writes OUT/charts.json and OUT/charts.tsv"""
import json, os, sys

rd = lambda p: [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8") if l.strip() and l[0] != "#"] if os.path.exists(p) else []
if sys.argv[1] == "check":
    out, name, *was = sys.argv[2:]; ok = True
    for t, w in zip(open(f"{out}/texts.txt").read().split(), was):
        k = next((float(r[1]) for r in rd(f"{out}/{t}/kld.tsv") if r[0] == name), None); same = k is not None and abs(k / float(w) - 1) < .01; ok &= same
        print(f"{name} on {t}: {k}, was {w}: {'the same test' if same else 'NOT THE SAME TEST'}")
    sys.exit(0 if ok else 1)
out, known, model = sys.argv[1:]; texts = open(f"{out}/texts.txt").read().split()
who = {l.split()[0]: l.split()[1] for l in open(f"{out}/files.txt")}; gb = {n: int(b) / 1e9 for n, b in rd(f"{out}/sizes.tsv")}
K = {t: {r[0]: {"kld": float(r[1]), "pm": float(r[2]), "top": float(r[3] or "nan")} for r in rd(f"{out}/{t}/kld.tsv")} for t in texts}
new = {n: {"who": who[n], "gb": gb[n], **{t: K[t][n] for t in texts}} for n in who if n in gb and all(n in K[t] for t in texts)}
R = {n: {**r, "new": False} for n, r in json.load(open(known))[model].items()}; R.update({n: {**r, "new": True} for n, r in new.items()})
if not new: sys.exit("no file was scored on every text")
print(f"{len(new)} files scored now, {len(R) - len(new)} from the runs before on the same test" + (". Sizes without the word table; every file read the same 8-bit table" if model == "qwen4" else ""))
print(f"{'file':20}{'GB':>7}" + "".join(f"{t:>12}{'+-':>8}{'top':>7}" for t in texts))
order = sorted(R.items(), key=lambda x: x[1]["gb"])
for n, r in order: print(f"{n:20}{r['gb']:7.2f}" + "".join(f"{r[t]['kld']:12.4f}{r[t]['pm']:8.4f}{r[t]['top']:7.1f}" for t in texts) + ("  new" if r["new"] else "") + ("" if r.get("public", True) else "  (not on the page)"))
print("lowest drift for the size: no smaller or equal file, from anyone, drifts less on the average of the texts")
mean = lambda r: sum(r[t]["kld"] for t in texts) / len(texts); best = 9e9
for n, r in order:
    if mean(r) < best: best = mean(r); print(f"  {n} ({r['who']}, {r['gb']:.2f} GB): {best:.4f}")
json.dump({"model": model, "texts": texts, "files": R}, open(f"{out}/charts.json", "w"), indent=1)
with open(f"{out}/charts.tsv", "w") as f:
    f.write("file\twho\tgb\tnew\t" + "\t".join(f"{t}\t{t}_pm\t{t}_top" for t in texts) + "\n")
    for n, r in order: f.write(f"{n}\t{r['who']}\t{r['gb']:.3f}\t{int(r['new'])}\t" + "\t".join(f"{r[t]['kld']}\t{r[t]['pm']}\t{r[t]['top']}" for t in texts) + "\n")
