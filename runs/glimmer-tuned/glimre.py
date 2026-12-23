#!/usr/bin/env python3
"""glimre.py: the small jobs of glimre.sh.

  check LINES FILE.gguf HEAD                 every planned tensor of FILE at the type LINES says, the output layer at HEAD
  split LINES OUT [NAME=LINES ...]           what still needs rounding: OUT/even.rx and OUT/odd.rx (names by layer), OUT/takes.txt (tensors an earlier size has
                                             at the same type, so its rounded copy is used)
  report OUT FILES SIZE...                   the table, the verdict for each size, OUT/result.json"""
import csv, json, os, re, statistics, sys

read = lambda p: {l.split("$=")[0].lstrip("^").replace("\\", ""): l.strip().split("$=")[1] for l in open(p) if "$=" in l}
NAME = {"11": "Muse-Glimmer-1.5-30B-WICK-3-R-IQ3_XXS.gguf", "12": "Muse-Glimmer-1.5-30B-WICK-12GB-R-IQ3_S.gguf", "14": "Muse-Glimmer-1.5-30B-WICK-14GB-R-Q3_K_M.gguf"}
STOCK = {"11": "IQ3_XXS", "12": "IQ3_S", "14": "Q3_K_M"}
# measured in the same test on Dec 23 (../glimmer-gsq-rco): size, wiki, code
XYLO = {"11": ("Xylolabs IQ2_XS", 11.48, .064387, .050486), "12": ("Xylolabs IQ3_XXS", 12.42, .044343, .034785), "14": ("Xylolabs Q3_K_XL", 14.10, .022343, .020826)}
OLD = (.068278, .056587)   # the 11.50 GB file on the page
UNROUNDED = {"RE-4K": ("Q4_K_M", .010692, .008290), "RE-5": ("Q5_K_M", .004190, .003257)}   # our published plans for those sizes, unrounded (../glimmer-4-5bit)


def check(lines, f, head):
    import gguf
    want = read(lines); got = {t.name: t.tensor_type.name.lower() for t in gguf.GGUFReader(f).tensors}; want["output.weight"] = head.lower()
    bad = [(n, t, got.get(n)) for n, t in want.items() if got.get(n) != t.lower()]
    if bad: sys.exit(f"{os.path.basename(f)}: {len(bad)} tensors at another type than planned, e.g. {bad[:3]}")
    print(f"{os.path.basename(f)}: {os.path.getsize(f)} bytes, every planned tensor at its type")


def split(lines, out, *done):
    want = read(lines); D = [(d.split("=", 1)[0], read(d.split("=", 1)[1])) for d in done]; todo = [[], []]; takes = {}
    for n, t in want.items():
        o = next((f for f, m in D if m.get(n) == t), None)
        if o: takes.setdefault(o, []).append(n)
        else: todo[int(n.split(".")[1]) % 2].append(n)
    rx = lambda ns: "^(" + "|".join(map(re.escape, ns)) + ")$"
    for k, ns in zip(("even", "odd"), todo): open(f"{out}/{k}.rx", "w").write(rx(ns) if ns else "")
    open(f"{out}/takes.txt", "w").writelines(f"{f}={rx(ns)}\n" for f, ns in takes.items())
    print(f"to round: {len(todo[0])} tensors in even layers, {len(todo[1])} in odd ones; {sum(map(len, takes.values()))} come rounded from an earlier size")


def kld(p): return {r[0]: (float(r[1]), float(r[2]), float(r[3] or 0)) for r in csv.reader(open(p), delimiter="\t") if r and r[0][0] != "#"}
def tps(p): return next((float(r["avg_ts"]) for r in csv.DictReader(open(p)) if int(r["n_gen"]) > 0), None) if os.path.exists(p) else None


def report(out, d, *sizes):
    W, C = kld(f"{out}/kld/kld.tsv"), kld(f"{out}/kld-code/kld.tsv"); res = {}
    row = lambda what, gb, w, c, top=None: print(f"{what:44} {gb:6.2f} GB  {w:8.4f}  {c:8.4f}" + (f"  {top:5.1f}%" if top else ""))
    print(f"{'file':44} {'size':>9}  {'wiki KLD':>8}  {'code KLD':>8}  same top word")
    for s in sizes:
        r, n, k = f"R-{s}", f"N-{s}", f"STOCK-{STOCK[s]}"; gb = lambda x: os.path.getsize(f"{d}/{x}.gguf") / 1e9; why = []
        if r not in W or r not in C: print(f"{s} GB: not made or not scored"); continue
        row(f"ours {s} GB, our rounding", gb(r), W[r][0], C[r][0], W[r][2])
        if n in W and n in C: row("   the same plan, ordinary rounding", gb(n), W[n][0], C[n][0], W[n][2])
        if s == "11": row("   the file on the page now", 11.50, *OLD)
        row("   stock " + STOCK[s], gb(k), W[k][0], C[k][0], W[k][2]); x = XYLO[s]; row("   " + x[0], *x[1:])
        for t, T in (("wiki", W), ("code", C)):
            if T[r][0] > T[k][0] - T[r][1] - T[k][1]: why.append(f"no clear gain over stock on {t}")
        if s == "11" and (W[r][0] > OLD[0] or C[r][0] > OLD[1]): why.append("not better than the file on the page on both texts")
        q = [a / b for a, b in ((tps(f"{out}/speed{i}-{r}.csv"), tps(f"{out}/speed{i}-{k}.csv")) for i in range(1, 6)) if a and b]; v = statistics.median(q) if len(q) >= 3 else None
        if v is None: why.append("speed not measured")
        elif v < .97: why.append(f"writes {100 * v:.1f}% as fast as stock")
        A = [json.load(open(p)) if os.path.exists(p) else None for p in (f"{out}/ask-{r}.json", f"{out}/ask-{k}.json")]
        if not A[0]: why.append("questions not asked")
        elif A[0]["right"] < 9 or A[0]["looped"]: why.append(f"{A[0]['right']} of 10 questions right, {A[0]['looped']} of 4 long replies loop")
        beat = W[r][0] < x[2] and C[r][0] < x[3]
        res[s] = {"verdict": "pass" if not why else "; ".join(why), "name": NAME[s], "gb": gb(r), "wiki": W[r], "code": C[r], "stock": {"type": STOCK[s], "gb": gb(k), "wiki": W[k], "code": C[k]}, "speed_vs_stock": v,
                  "tps": statistics.median([t for t in (tps(f"{out}/speed{i}-{r}.csv") for i in range(1, 6)) if t] or [0]), "ask": A[0] and [A[0]["right"], A[0]["looped"]], "ask_stock": A[1] and [A[1]["right"], A[1]["looped"]], "beats_xylolabs": beat}
    for s, r in res.items():
        x = XYLO[s]; pc = lambda a, b: f"{abs(1 - a / b) * 100:.0f}% {'less' if a < b else 'MORE'}"
        print(f"{s} GB: {'PASS' if r['verdict'] == 'pass' else 'NO: ' + r['verdict']}; against {x[0]}: {pc(r['wiki'][0], x[2])} drift on wiki, {pc(r['code'][0], x[3])} on code; "
              + (f"writes {100 * r['speed_vs_stock']:.1f}% as fast as stock" if r["speed_vs_stock"] else "speed not measured") + (f"; {r['ask'][0]} of 10 questions, {r['ask'][1]} of 4 long replies loop (stock {r['ask_stock'] or 'not asked'})" if r["ask"] else ""))
    k = "STOCK-IQ3_XXS"
    if k in W: ok = abs(W[k][0] / .105269 - 1) < .04 and abs(C[k][0] / .081621 - 1) < .04; print("stock IQ3_XXS against its earlier score (0.1053 / 0.0816): " + ("the same test" if ok else "NOT THE SAME TEST"))
    for n, (t, w, c) in UNROUNDED.items():
        if n in W and n in C: print(f"a new plan for {t} at the same bytes, unrounded: wiki {W[n][0]:.4f} against {w:.4f} ({100 * W[n][0] / w - 100:+.0f}%), code {C[n][0]:.4f} against {c:.4f} ({100 * C[n][0] / c - 100:+.0f}%)")
    json.dump({"sizes": res, "card": open(f"{out}/gpu.txt").read().split(",")[0].strip()}, open(f"{out}/result.json", "w"), indent=1)


if __name__ == "__main__": {"check": check, "split": split, "report": report}[sys.argv[1]](*sys.argv[2:])
