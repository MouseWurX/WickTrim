#!/usr/bin/env python3
"""glimwhy.py: the arithmetic of glimwhy.sh. KNOWN.json has the finished files' scores on the same texts.

  same OUT KNOWN            did our finished file come back within 1% of its earlier score?
  check LINES FILE          every planned tensor of FILE at the type LINES says
  plan OUT KNOWN            the gap to Xylolabs' finished file, split into plan, our rounding and theirs
  layers OUT KNOWN          the three layers with each rounding, piece by piece
  report OUT KNOWN          all of it, what our finished file would score with each text, and what to do"""
import json, os, re, statistics as st, sys

TEXTS = ("wiki-new", "code-c", "code-more"); THEIRS = {"11": "XYLO-IQ2_XS", "12": "XYLO-IQ3_XXS"}; FINISHED = {"11": "OURS-11.5", "12": "OURS-12.4"}
WHAT = {"ORDINARY": "ordinary rounding", "OLD-TEXT": "ours, the old text", "GENERAL": "ours, general text", "CODER": "ours, coder text"}


def scores(out):
    r = {}
    for t in TEXTS:
        p = f"{out}/{t}/kld.tsv"
        for l in open(p, encoding="utf-8") if os.path.exists(p) else []:
            f = l.rstrip("\n").split("\t")
            if l.strip() and l[0] != "#": r.setdefault(f[0], {})[t] = float(f[1])
    return r


def pieces(out, t, n):
    """KLD of each piece, from the running mean llama-perplexity prints"""
    s = open(f"{out}/{t}/kld-{n}.log", encoding="utf-8", errors="replace").read()
    m = [float(x) for x in re.findall(r"^\s*\d+\s+[\d.]+ ±\s+[\d.]+\s+-?[\d.]+ ±\s+[\d.]+\s+(-?[\d.]+) ±", s, re.M)]
    return [(i + 1) * m[i] - (i * m[i - 1] if i else 0) for i in range(len(m))]


def pct(a, b): return "the same" if abs(a / b - 1) < .005 else f"{abs(a / b - 1):.0%} {'less' if a < b else 'MORE'}"


def clear(out, t, a, b):
    d = [x - y for x, y in zip(pieces(out, t, a), pieces(out, t, b))]
    return len(d) > 2 and abs(st.mean(d)) > 2.04 * st.stdev(d) / len(d) ** .5


def whole(r, n): return n in r and all(t in r[n] for t in TEXTS)


def plan(out, known, sizes=("11",)):
    r = scores(out)
    for s in sizes:
        if not (whole(r, f"N-{s}") and whole(r, f"X-{s}")): print(f"size {s}: not scored"); continue
        print(f"\nsize {s}: where the gap comes from\n{'text':11}{'our plan':>10}{'their plan':>12}{'ours done':>11}{'theirs done':>13}")
        for t in TEXTS:
            n, x, o, y = r[f"N-{s}"][t], r[f"X-{s}"][t], known[FINISHED[s]][t], known[THEIRS[s]][t]
            print(f"{t:11}{n:10.4f}{x:12.4f}{o:11.4f}{y:13.4f}   our plan has {pct(n, x)} drift{'' if clear(out, t, f'N-{s}', f'X-{s}') else ' (level)'}; our rounding: {pct(o, n)}; theirs: {pct(y, x)}")


def layers(out, known):
    r = scores(out); A = [a for a in WHAT if whole(r, a)]
    print(f"\nthree layers alone, the rest at full size\n{'':22}" + "".join(f"{t:>12}" for t in TEXTS))
    for a in A: print(f"{WHAT[a]:22}" + "".join(f"{r[a][t]:12.5f}" for t in TEXTS))
    for a, b in (("OLD-TEXT", "ORDINARY"), ("GENERAL", "ORDINARY"), ("GENERAL", "OLD-TEXT"), ("CODER", "ORDINARY"), ("CODER", "GENERAL")):
        if a in A and b in A: print(f"  {WHAT[a]} against {WHAT[b]}: " + ", ".join(f"{t} {pct(r[a][t], r[b][t])}{'' if clear(out, t, a, b) else ' (level)'}" for t in TEXTS))


def report(out, known):
    r = scores(out); plan(out, known, ("11", "12") if "N-12" in r else ("11",)); layers(out, known); F = {}
    print(f"\nwhat the finished 11.5 GB file would score, if the whole model gains what three layers did\n{'':22}" + "".join(f"{t:>12}" for t in TEXTS))
    for a in ("OLD-TEXT", "GENERAL", "CODER"):
        if whole(r, a): F[a] = {t: r["N-11"][t] * r[a][t] / r["ORDINARY"][t] for t in TEXTS}; print(f"{WHAT[a]:22}" + "".join(f"{F[a][t]:12.4f}" for t in TEXTS))
    print(f"{'really, the old text':22}" + "".join(f"{known['OURS-11.5'][t]:12.4f}" for t in TEXTS) + "   (how far off the line two above is, this forecast is)")
    print(f"{'Xylolabs, finished':22}" + "".join(f"{known['XYLO-IQ2_XS'][t]:12.4f}" for t in TEXTS))
    w = "wiki-new"; behind = r["N-11"][w] > r["X-11"][w] and clear(out, w, "N-11", "X-11"); g, o, q = r["GENERAL"], r["OLD-TEXT"], r["ORDINARY"]
    fixes = g[w] < o[w] and clear(out, w, "GENERAL", "OLD-TEXT") and all(g[t] < q[t] * 1.005 for t in TEXTS); print()
    if behind: print("PLAN: ours is behind Xylolabs' types on fresh wiki before any rounding, so it needs planning again first")
    else: print("PLAN: ours is not behind Xylolabs' types on fresh wiki before rounding, so the plan can stay")
    if fixes: print("TEXT: the general text beats the old one on wiki and is no worse than ordinary rounding anywhere")
    else: print("TEXT: the general text does not clearly fix wiki")
    print("NEXT: " + {(0, 1): "round all three sizes again with the general text", (1, 1): "plan again, then round with the general text", (1, 0): "plan again; keep the text question open", (0, 0): "neither fixes it: tune the 14.1 GB file and publish"}[(int(behind), int(fixes))])
    json.dump({"scores": r, "forecast": F, "plan_behind": behind, "text_fixes": fixes}, open(f"{out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "check":
        import gguf

        want = {l.split("$=")[0].lstrip("^").replace("\\", ""): l.strip().split("$=")[1].lower() for l in open(a[0]) if "$=" in l}; got = {t.name: t.tensor_type.name.lower() for t in gguf.GGUFReader(a[1]).tensors}
        bad = [(n, t, got.get(n)) for n, t in want.items() if got.get(n) != t]
        if bad: sys.exit(f"{os.path.basename(a[1])}: {len(bad)} tensors at another type than planned, e.g. {bad[:3]}")
        print(f"{os.path.basename(a[1])}: {os.path.getsize(a[1])} bytes, every planned tensor at its type"); sys.exit()
    known = json.load(open(a[1]))
    if what == "same":
        n, o = scores(a[0])["R-11"]["wiki-new"], known["OURS-11.5"]["wiki-new"]; ok = abs(n / o - 1) < .01
        print(f"our finished file: {n:.4f}, was {o:.4f}: " + ("the same test" if ok else "NOT THE SAME TEST")); sys.exit(0 if ok else 1)
    {"plan": plan, "layers": layers, "report": report}[what](a[0], known)
