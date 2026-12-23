#!/usr/bin/env python3
"""joinreport.py OUT FILES STOCK.tsv SIZES: what the new joining matrices did at each size, and OUT/result.json for joinpublish.py.
A size passes when the new file beats the one on the page on wikitext-2 by more than both error margins without being worse on code, beats stock, and
stock with the same change where that was scored, and answers both prompts right. The 8-bit word embeddings are taken on the same rule against NEW.
Speed is reported beside stock's; under 97% needs SLOW_OK in the publish stage."""
import csv, json, os, sys

out, files, stockf, sizes = sys.argv[1:]; Q = {"3": "IQ3_XXS", "4": "IQ4_XS", "4K": "Q4_K_M", "5": "Q5_K_M"}


def tsv(p): return {r[0]: r for r in csv.reader(open(p), delimiter="\t") if r and r[0][0] != "#"} if os.path.exists(p) else {}
W, C, ST = tsv(f"{out}/kld/kld.tsv"), tsv(f"{out}/kld-code/kld.tsv"), tsv(stockf)


def speed(n):
    try: return next(float(r["avg_ts"]) for r in csv.DictReader(open(f"{out}/bench-{n}.csv")) if r.get("n_gen") not in (None, "0"))
    except (OSError, StopIteration): return None


def num(n):  # wiki, +-, same top, code, +-, speed; None when it was not scored
    if n in W and n in C: v = [float(x) for x in (W[n][1], W[n][2], W[n][3], C[n][1], C[n][2])]
    elif n.startswith("STOCK-") and "STOCK-" + Q[n[6:]] in ST: v = [float(x) for x in ST["STOCK-" + Q[n[6:]]][1:6]]
    else: return None
    return dict(zip(("wiki", "wiki_pm", "top", "code", "code_pm", "tps"), v + [speed(n)]))


def beats(a, b): return a["wiki"] < b["wiki"] - a["wiki_pm"] - b["wiki_pm"] and a["code"] <= b["code"] + a["code_pm"] + b["code_pm"]
def right(n):
    p = f"{out}/complete-{n}.txt"; a = [l.split("\t")[-1].lower() for l in open(p)] if os.path.exists(p) else []
    return len(a) == 2 and "paris" in a[0] and ("four" in a[1] or "4" in a[1])


rd = lambda n: open(f"{out}/sha-{n}.txt").read().strip()
gb = lambda n: os.path.getsize(f"{files}/{n}.gguf") / 1e9
page = json.load(open(f"{out}/page.json")); res = {"page_rev": page["page_rev"], "card": open(f"{out}/gpu.txt").read().split(",")[0].replace("NVIDIA ", "").strip(), "files": {}}
print("size     file                        GB   wiki KLD    code KLD   same top   write   of stock")
for s in sizes.split():
    old, new, st, sj, ne = (num(f"{x}-{s}") for x in ("OLD", "NEW", "STOCK", "SJ", "NEWE"))
    if not old or not new: print(f"{Q[s]}: not scored"); continue
    pick = "NEWE" if ne and beats(ne, new) and right(f"NEWE-{s}") else "NEW"; n = ne if pick == "NEWE" else new; why = []
    if not beats(n, old): why.append("no clear gain over the file on the page")
    if not st or not beats(n, st): why.append("does not beat stock")
    if sj and not beats(n, sj): why.append("does not beat stock with the same joining matrices")
    if not right(f"{pick}-{s}"): why.append("a sanity prompt is wrong")
    ratio = n["tps"] / st["tps"] if st and n["tps"] and st["tps"] else None
    if ratio is None: why.append("speed was not measured")
    size = {"old": gb(f"OLD-{s}"), "new": gb(f"{pick}-{s}")}; size["plain"] = gb(f"NEW-{s}")
    for lab, v, g in ((("on the page now", old, size["old"]), ("new joining matrices", new, size["plain"]), ("  + 8-bit embeddings", ne, gb(f"NEWE-{s}") if ne else 0), ("stock", st, size["old"]), ("stock, same matrices", sj, size["plain"]))):
        if v: print(f"{Q[s]:8} {lab:22} {g:7.2f}   {v['wiki']:.4f}      {v['code']:.4f}     {v['top']:.1f}%   " + (f"{v['tps']:5.1f}   {100 * v['tps'] / st['tps']:5.1f}%" if v["tps"] and st["tps"] else "    -"))
    verdict = "pass" if not why else "no: " + "; ".join(why); slow = ratio is not None and ratio < 0.97
    print(f"{Q[s]:8} -> {pick}: {verdict}" + (f"; writes {100 * ratio:.1f}% as fast as stock" + (", under the 97% bar" if slow else "") if ratio else ""))
    res["files"][s] = {"pick": pick, "verdict": verdict, "slow": slow, "ratio": ratio, "old_sha256": rd(f"OLD-{s}"), "new_sha256": rd(f"{pick}-{s}"), "gb": size, "old": old, "new": n, "stock": st, "sj": sj}
json.dump(res, open(f"{out}/result.json", "w"), indent=1)
