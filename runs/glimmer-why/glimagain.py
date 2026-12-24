#!/usr/bin/env python3
"""glimagain.py: the arithmetic of glimagain.sh. KNOWN.json has the finished files' scores on the same texts.

  layers LINES PART HALF    the regex of the planned matrices in PART (quarter, second, rest, or all) of the layers; HALF 0 or 1: every other layer of it, for two programs
  check LINES FILE          every planned tensor of FILE at the type LINES says
  same OUT KNOWN            did the plan with ordinary rounding come back within 1% of its earlier score?
  stage OUT NEW OLD         is the new rounding of part of the layers worth going on with? exit 3 = stop
  report OUT KNOWN          the finished file against ordinary rounding, the file on the page and Xylolabs', and whether to heal it"""
import json, os, re, statistics as st, sys

TEXTS = ("wiki-new", "code-c", "code-more"); EACH = 8


def scores(out, texts=TEXTS):
    r = {}
    for t in texts:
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


def clear(p, q, z=2.04):
    d = [x - y for x, y in zip(p, q)]
    return len(d) > 2 and abs(st.mean(d)) > z * st.stdev(d) / len(d) ** .5


def lines(p):
    return {l.split("$=")[0].lstrip("^").replace("\\", ""): l.strip().split("$=")[1].lower() for l in open(p) if "$=" in l}


def layers(p, part, half):
    names = [m for m in (re.fullmatch(r"blk\.(\d+)\.((?:attn_(?:gate|k|output|q|v)|ffn_(?:down|gate|up)))\.weight", n) for n in lines(p)) if m]
    L = sorted({int(m[1]) for m in names}); own = {"quarter": lambda i: i % 4 == 2, "second": lambda i: i % 4 == 0, "rest": lambda i: i % 2 == 1, "all": lambda i: True}[part]
    L = [x for i, x in enumerate(L) if own(i)]
    if half != "both": L = L[int(half)::2]
    if not L: sys.exit("glimagain: no layers")
    print(r"^blk\.(" + "|".join(map(str, L)) + r")\.(attn_(gate|k|output|q|v)|ffn_(down|gate|up))\.weight$")


def stage(out, new, old):
    r = scores(out); w = "wiki-new"; P = lambda t, n: pieces(out, t, n); why = []; say = lambda t, a, b: pct(r[a][t], r[b][t]) + ("" if clear(P(t, a), P(t, b)) else " (level)")
    print(f"{new} against ordinary rounding: " + ", ".join(f"{t} {say(t, new, 'N-11')}" for t in TEXTS))
    print(f"{old} (the old text, the same layers) against ordinary rounding: {w} {say(w, old, 'N-11')}"); print(f"{new} against {old}: {w} {say(w, new, old)}")
    if not (r[old][w] > r["N-11"][w] and clear(P(w, old), P(w, "N-11"))): print("note: the old rounding does not show its wiki loss on these layers yet, so passing here says less")
    for t in TEXTS:
        if r[new][t] > r["N-11"][t] and clear(P(t, new), P(t, "N-11")): why.append(f"it adds drift on {t}")
    if not r[new][w] < r[old][w]: why.append("on wiki it is no better than the old rounding of the same layers")
    print("STOP: " + "; ".join(why) if why else "GO ON"); sys.exit(3 if why else 0)


def report(out, known):
    k = known["files"]; r = scores(out); n = r["R-11"]; F = {"the new rounding": n, "ordinary rounding": r["N-11"], "the old rounding": k["OURS-11.5"], "on the page now (tuned)": k["TUNED-11.5"], "Xylolabs IQ2_XS": k["XYLO-IQ2_XS"]}
    print(f"\n{'11.5 GB, drift':26}" + "".join(f"{t:>12}" for t in TEXTS))
    for a, x in F.items(): print(f"{a:26}" + "".join(f"{x[t]:12.4f}" for t in TEXTS) + ("" if x is n else "   ours: " + ", ".join(pct(n[t], x[t]) for t in TEXTS)))
    print("on the way, wiki: " + ", ".join(f"{a} {r[a]['wiki-new']:.4f}" for a in ("OLD-QUARTER", "NEW-QUARTER", "OLD-HALF", "NEW-HALF") if "wiki-new" in r.get(a, {})))
    lang = {}
    if os.path.exists(f"{out}/langs/kld-R-11.log"):
        c = pieces(out, "langs", "R-11"); L = known["languages"]; P = known["pieces"]
        if len(c) >= EACH * len(L) - 1:
            print(f"\n{'by language':14}{'new':>9}{'page':>9}{'Xylolabs':>10}")
            for i, l in enumerate(L):
                s = slice(i * EACH, (i + 1) * EACH); a, b, x = c[s], P["TUNED-11.5"][s], P["XYLO-IQ2_XS"][s]; lang[l] = [st.mean(a), st.mean(b), st.mean(x)]
                print(f"{l:14}" + "".join(f"{v:{w}.4f}" for v, w in zip(lang[l], (9, 9, 10))) + f"   against the page {pct(st.mean(a), st.mean(b))}{'' if clear(a, b, 2.36) else ' (level)'}, against Xylolabs {pct(st.mean(a), st.mean(x))}{'' if clear(a, x, 2.36) else ' (level)'}")
        else: print(f"languages: only {len(c)} pieces in the log, no table")
    page = all(n[t] < k["TUNED-11.5"][t] for t in TEXTS); plain = all(n[t] < r["N-11"][t] for t in TEXTS); xy = all(n[t] < k["XYLO-IQ2_XS"][t] for t in TEXTS)
    print("\nAGAINST ORDINARY ROUNDING: " + ("less drift on every text" if plain else "NOT better on every text")); print("AGAINST XYLOLABS: " + ("less drift on every text" if xy else "NOT better on every text"))
    print("HEAL: " + ("yes, it beats the file on the page on every fresh text" if page and plain else "NOT YET: it does not beat both the file on the page and ordinary rounding on every fresh text. Decide again before the heal"))
    json.dump({"scores": r, "languages": lang, "beats_page": page, "beats_ordinary": plain, "beats_xylolabs": xy}, open(f"{out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "layers": layers(*a)
    elif what == "stage": stage(*a)
    elif what == "check":
        import gguf

        want = lines(a[0]); got = {t.name: t.tensor_type.name.lower() for t in gguf.GGUFReader(a[1]).tensors}; bad = [(n, t, got.get(n)) for n, t in want.items() if got.get(n) != t]
        if bad: sys.exit(f"{os.path.basename(a[1])}: {len(bad)} tensors at another type than planned, e.g. {bad[:3]}")
        print(f"{os.path.basename(a[1])}: {os.path.getsize(a[1])} bytes, every planned tensor at its type")
    elif what == "same":
        n, k = scores(a[0])["N-11"], json.load(open(a[1]))["files"]["PLAN-11.5"]; ok = all(abs(n[t] / k[t] - 1) < .01 for t in TEXTS)
        print("ordinary rounding: " + ", ".join(f"{t} {n[t]:.4f} was {k[t]:.4f}" for t in TEXTS) + (": the same test" if ok else ": NOT THE SAME TEST")); sys.exit(0 if ok else 1)
    elif what == "report": report(a[0], json.load(open(a[1])))
    else: sys.exit(f"glimagain: {what}?")
