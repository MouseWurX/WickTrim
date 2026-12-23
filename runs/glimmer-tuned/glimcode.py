#!/usr/bin/env python3
"""same OUT ROUND1.json                          did our old file come back within 1% of round one on each text?
report OUT ROUND1.json LANGS.json CHUNKS      every file on the three fresh texts, then each language: ours against Xylolabs' file of the same size, chunk by chunk"""
import json, os, re, statistics as st, sys

TEXTS = ("wiki-new", "code-c", "code-more"); PAIRS = [("OURS-11.5", "XYLO-IQ2_XS"), ("TUNED-11.5", "XYLO-IQ2_XS"), ("TUNED-11.5", "OURS-11.5"), ("OURS-12.4", "XYLO-IQ3_XXS")]
rd = lambda p: [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8") if l.strip() and l[0] != "#"] if os.path.exists(p) else []


def chunks(p):
    """KLD of each piece, from the running mean llama-perplexity prints"""
    t = open(p, encoding="utf-8", errors="replace").read()
    m = [float(x) for x in re.findall(r"^\s*\d+\s+[\d.]+ ±\s+[\d.]+\s+-?[\d.]+ ±\s+[\d.]+\s+(-?[\d.]+) ±", t, re.M)]
    return [(i + 1) * m[i] - (i * m[i - 1] if i else 0) for i in range(len(m))]


what, out, old, *a = sys.argv[1:]
K = {t: {r[0]: {"kld": float(r[1]), "pm": float(r[2]), "top": float(r[3])} for r in rd(f"{out}/{t}/kld.tsv")} for t in TEXTS + ("langs",)}; was = json.load(open(old))["files"]
same = all("OURS-NOW" in K[t] and abs(K[t]["OURS-NOW"]["kld"] / was["OURS-NOW"][t]["kld"] - 1) < .01 for t in TEXTS)
if what == "same": print("same test as round one: our old file comes back the same" if same else "NOT THE SAME TEST as round one: " + ", ".join(f"{t} {K[t].get('OURS-NOW', {}).get('kld')} was {was['OURS-NOW'][t]['kld']}" for t in TEXTS)); sys.exit(0 if same else 1)
gb = {n: int(b) / 1e9 for n, b in rd(f"{out}/sizes.tsv")}
R = {n: {"gb": g, **{t: K[t][n] for t in TEXTS}} for n, g in gb.items() if all(n in K[t] for t in TEXTS)}
if same: R = {**{n: r for n, r in was.items() if n not in R}, **R}
print(f"{'file':14}{'GB':>7}" + "".join(f"{t:>12}{'+-':>8}{'top':>7}" for t in TEXTS))
for n, r in sorted(R.items(), key=lambda x: x[1]["gb"]): print(f"{n:14}{r['gb']:7.2f}" + "".join(f"{r[t]['kld']:12.4f}{r[t]['pm']:8.4f}{r[t]['top']:7.1f}" for t in TEXTS))
say = lambda a, b: "the same" if abs(1 - a / b) < .005 else f"{abs(1 - a / b):.0%} {'less' if a < b else 'MORE'}"
for x, y in PAIRS + [("OURS-14.1", "XYLO-Q3_K_XL")]:
    if x in R and y in R: print(f"{x} against {y} ({R[x]['gb'] - R[y]['gb']:+.2f} GB): " + ", ".join(f"{t} {say(R[x][t]['kld'], R[y][t]['kld'])}" for t in TEXTS))
L = json.load(open(a[0]))["languages"]; each = int(a[1]) // len(L); C = {n: chunks(f"{out}/langs/kld-{n}.log") for n in K["langs"]}; res = {}
for n, c in C.items():
    if len(c) < each * len(L): print(f"{n}: {len(c)} of {each * len(L)} pieces in the language log" + ("" if len(c) < each * len(L) - 1 else f", so {L[-1]} has {each - 1}"))
C = {n: c for n, c in C.items() if len(c) >= each * len(L) - 1}  # two tokens merge where the languages join, which can cost the last piece
for x, y in PAIRS:
    if x not in C or y not in C: continue
    print(f"\n{x} against {y}, drift by language ({each} pieces each; clear = outside the 95% range of the piece by piece difference)")
    for i, l in enumerate(L):
        p, q = C[x][i * each:(i + 1) * each], C[y][i * each:(i + 1) * each]; d = [u - v for u, v in zip(p, q)]; se = st.stdev(d) / len(d) ** .5 if len(d) > 1 else 0; m, k = st.mean(p), st.mean(q)
        res.setdefault(f"{x}|{y}", {})[l] = {"ours": m, "theirs": k, "diff_se": se}; print(f"  {l:14}{m:8.4f}{k:9.4f}   {say(m, k):9}{'clear' if abs(m - k) > 2.36 * se else 'level'}")
if "TUNED-11.5" in R and all(R["TUNED-11.5"][t]["kld"] < R["OURS-11.5"][t]["kld"] for t in TEXTS): open(f"{out}/tuned-better", "w").write("yes\n"); print("\nFORWARD TUNE: less drift on every fresh text")
elif "TUNED-11.5" in R: print("\nFORWARD TUNE: not better on every fresh text, so it is not kept")
json.dump({"files": R, "same_test": same, "languages": res}, open(f"{out}/result.json", "w"), indent=1)
