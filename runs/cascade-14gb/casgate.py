#!/usr/bin/env python3
"""casgate.py OUT W TP: the release check (wick_budget.py gate: KLD past both margins, same top word 80%, write speed 97%, sanity
prompts) for WICK against the better of the two plain mixes of its size; its code KLD must beat both mixes', and it must answer about as
well as the all-MXFP4 file (one question of slack, no more loops). Writes OUT/pass.txt and OUT/yardstick.txt."""
import json, os, shutil, subprocess, sys

out, w, tp = sys.argv[1:4]; MIX = ("MIX-UPDOWN", "MIX-LAYERS")
rows = lambda p: {l.split("\t")[0]: l for l in open(p) if l.strip() and not l.startswith("#")} if os.path.exists(p) else {}
kld, code = rows(f"{out}/kld/kld.tsv"), rows(f"{out}/kld-code/kld.tsv"); num = lambda t, n: [float(x) for x in t[n].split("\t")[1:3]]
for n in ("WICK", "PLAN", *MIX):
    if n not in kld or n not in code: sys.exit(f"casgate: no KLD row for {n}")
T = min(MIX, key=lambda n: num(kld, n)[0]); open(f"{out}/yardstick.txt", "w").write(T); verdict = {}
for n in ("PLAN", "WICK"):
    d = os.path.join(w, "gate-" + n); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); ren = {n: "WICK-3", T: "STOCK-IQ3_XXS"}
    for a, b in ren.items():
        for pre, ext in (("bench", "csv"), ("complete", "txt")): shutil.copy(f"{out}/{pre}-{a}.{ext}", f"{d}/{pre}-{b}.{ext}")
        os.symlink(f"{w}/files/{a}.gguf", f"{d}/{b}.gguf")
    open(d + "/kld.tsv", "w").write("".join(b + kld[a][len(a):] for a, b in ren.items())); open(d + "/answers.tsv", "w").close()
    g = subprocess.run([sys.executable, f"{tp}/wick_budget.py", "gate", "--kld", d + "/kld.tsv", "--sizes", "3", "--keep", d, "--answers", d + "/answers.tsv", "--bench", d, "--complete", d], capture_output=True, text=True)
    line = g.stdout.strip(); verdict[n] = line.split("\t")[1] if line else "fail"
    print(f"{n} vs {T}: {verdict[n]}\t{line.split(chr(9), 4)[-1] if line else g.stderr[-300:]}")
c = {n: num(code, n) for n in ("WICK", *MIX)}; code_ok = all(c[m][0] - c["WICK"][0] > c[m][1] + c["WICK"][1] for m in MIX)
print(f"code: WICK {c['WICK'][0]}, " + ", ".join(f"{m} {c[m][0]}" for m in MIX) + (": better" if code_ok else ": NOT better"))
a, b = (json.load(open(f"{out}/ask-{n}.json")) for n in ("WICK", "STOCK-MXFP4E")); ask = a["right"] >= max(b["right"] - 1, 8) and a["looped"] <= b["looped"]
print(f"answers: WICK {a['right']} of {a['asked']} right, {a['looped']} loops; all-MXFP4 {b['right']} right, {b['looped']} loops" + ("" if ask else ": NOT good enough"))
good = verdict["WICK"] == "pass" and code_ok and ask; open(out + "/pass.txt", "w").write("pass" if good else "fail"); print("gate:", "pass" if good else "fail")
