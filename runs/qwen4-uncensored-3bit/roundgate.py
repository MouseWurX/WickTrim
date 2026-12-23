#!/usr/bin/env python3
"""roundgate.py OUT W TP "SIZES": the release check (wick_budget.py gate) for each rounded file, run
twice: against its stock file and against the current WickTrim file it was made from. Each run gets its own folder
where the rounded file is named WICK-<s> and the file it is judged against STOCK-<type>, with their KLD, answers, speed and
sanity rows renamed to match. A size passes only if both say pass and its KLD on code is not worse than either. Writes OUT/round-pass.txt (the sizes that pass)."""
import os, shutil, subprocess, sys

out, w, tp, sizes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split()


def rows(p):
    return {l.split("\t")[0]: l for l in open(p) if l.strip() and not l.startswith("#")} if os.path.exists(p) else {}


code = rows(os.path.join(out, "kld-code", "kld.tsv"))
kld, ans = rows(os.path.join(out, "kld", "kld.tsv")), rows(os.path.join(out, "kld-answers", "answers.tsv"))
passed = []
for s in sizes:
    T = "IQ3_XXS" if s == "3" else "IQ4_XS"
    if f"R-{s}" not in kld:
        continue
    verdicts = []
    for vs, src, src_file in (("stock", f"STOCK-{T}", f"STOCK-{T}.gguf"), ("current WickTrim", f"WICK-{s}", f"WICK-{s}-{T}.gguf")):
        d = os.path.join(w, f"gate-{s}-{vs.split()[-1]}")
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        ren = {f"R-{s}": f"WICK-{s}", src: f"STOCK-{T}"}
        for name, dst in ren.items():
            for fn, rp in ((f"bench-{name}.csv", f"bench-{dst}.csv"), (f"complete-{name}.txt", f"complete-{dst}.txt")):
                if os.path.exists(os.path.join(out, fn)):
                    shutil.copy(os.path.join(out, fn), os.path.join(d, rp))
        os.symlink(os.path.join(w, "files", f"WICK-{s}-R.gguf"), os.path.join(d, f"WICK-{s}.gguf"))
        os.symlink(os.path.join(w, "files", src_file), os.path.join(d, f"STOCK-{T}.gguf"))
        for tbl, nm in ((kld, "kld.tsv"), (ans, "answers.tsv")):
            with open(os.path.join(d, nm), "w") as fo:
                for name, dst in ren.items():
                    if name in tbl:
                        fo.write(dst + tbl[name][len(name):])
        g = subprocess.run([sys.executable, os.path.join(tp, "wick_budget.py"), "gate", "--kld", os.path.join(d, "kld.tsv"), "--sizes", s,
                            "--keep", d, "--answers", os.path.join(d, "answers.tsv"), "--bench", d, "--complete", d],
                           capture_output=True, text=True)
        line = g.stdout.strip()
        v = line.split("\t")[1] if line else "fail"
        print(f"R-{s} vs {vs} ({src}): {v}\t{line.split(chr(9), 4)[-1] if line else g.stderr[-300:]}")
        verdicts.append(v)
    c = lambda n: [float(v) for v in code[n].split("\t")[1:3]] if n in code else None
    r, w0, st = c(f"R-{s}"), c(f"WICK-{s}"), c(f"STOCK-{T}")
    ok = bool(r and w0 and st) and all(r[0] <= o[0] + r[1] + o[1] for o in (w0, st))
    print(f"R-{s} on code: KLD {r and r[0]} vs {w0 and w0[0]} (current WickTrim) and {st and st[0]} (stock): {'not worse' if ok else 'WORSE or missing'}")
    if verdicts == ["pass", "pass"] and ok:
        passed.append(s)
open(os.path.join(out, "round-pass.txt"), "w").write(" ".join(passed) + "\n")
print("passes both:", " ".join(passed) or "none")
