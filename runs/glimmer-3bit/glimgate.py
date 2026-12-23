#!/usr/bin/env python3
"""glimgate.py OUT W TP: the release check (wick_budget.py gate) for R-3 and for the plan alone, each against stock
IQ3_XXS, and R-3's KLD on code, which must be under stock's by more than both margins. Writes OUT/pass.txt: pass or fail."""
import os, shutil, subprocess, sys

out, w, tp = sys.argv[1:4]; T = "STOCK-IQ3_XXS"
rows = lambda p: {l.split("\t")[0]: l for l in open(p) if l.strip() and not l.startswith("#")} if os.path.exists(p) else {}
kld, code = rows(f"{out}/kld/kld.tsv"), rows(f"{out}/kld-code/kld.tsv"); verdict = {}
for n in ("PLAN-3", "R-3"):
    d = os.path.join(w, "gate-" + n); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); ren = {n: "WICK-3", T: T}
    if n not in kld or T not in kld: sys.exit(f"glimgate: no KLD row for {n} or {T}")
    for a, b in ren.items():
        for pre, ext in (("bench", "csv"), ("complete", "txt")):
            if os.path.exists(f"{out}/{pre}-{a}.{ext}"): shutil.copy(f"{out}/{pre}-{a}.{ext}", f"{d}/{pre}-{b}.{ext}")
        os.symlink(f"{w}/files/{a}.gguf", f"{d}/{b}.gguf")
    open(d + "/kld.tsv", "w").write("".join(b + kld[a][len(a):] for a, b in ren.items())); open(d + "/answers.tsv", "w").close()
    g = subprocess.run([sys.executable, f"{tp}/wick_budget.py", "gate", "--kld", d + "/kld.tsv", "--sizes", "3", "--keep", d, "--answers", d + "/answers.tsv",
                        "--bench", d, "--complete", d], capture_output=True, text=True)
    line = g.stdout.strip(); verdict[n] = line.split("\t")[1] if line else "fail"
    print(f"{n} vs stock IQ3_XXS: {verdict[n]}\t{line.split(chr(9), 4)[-1] if line else g.stderr[-300:]}")
num = lambda n: [float(x) for x in code[n].split("\t")[1:3]]
ok = "R-3" in code and T in code and num(T)[0] - num("R-3")[0] > num(T)[1] + num("R-3")[1]
print(f"R-3 on code: {num('R-3')[0] if 'R-3' in code else 'missing'} vs {num(T)[0] if T in code else 'missing'} (stock): {'better' if ok else 'NOT better'}")
good = verdict["R-3"] == "pass" and ok; open(out + "/pass.txt", "w").write("pass" if good else "fail"); print("gate:", "pass" if good else "fail")
