#!/usr/bin/env python3
"""glimsplit.py: the arithmetic of glimsplit.sh.

  probes                               NAME<TAB>REGEX a line: the twelve groups that are squeezed one at a time
  check LINES FILE.gguf HEAD           every planned tensor of FILE at the type LINES says, the output layer at HEAD
  plan OUT BUDGET TABLES...            what each group really cost (OUT/kld, OUT/kld-code) against what TABLES said, and the new mixes from it
  report OUT TABLES...                 the table, and the verdict

The tables (plain_drift.py, put on the measured scale of six whole layers by plain_correct.py) say how a layer's drift is shared among its matrices. Nobody had
checked that share. Here the matrices are split two ways: by depth and half (front, middle and back third; attention or feed-forward), and by kind (attn_q,
ffn_down ...). Each group goes to IQ2_XXS alone, from Xylolabs' mix. The prices are then scaled, depth and kind in turn, until they add up to every measured cost."""
import json, math, os, re, sys

RX = re.compile(r"blk\.(\d+)\.(attn_(?:gate|k|output|q|v)|ffn_(?:down|gate|up))\.weight$"); LAYERS = 52
DEPTH = {"front": range(0, 19), "mid": range(19, 37), "back": range(37, LAYERS)}
KINDS = ("attn_q", "attn_output", "attn_gate", "ffn_down", "ffn_up", "ffn_gate")   # attn_k and attn_v are 1% of the bytes and share the others' depth factor
BITS = {"iq2_xxs": 2.0625, "iq2_xs": 2.3125, "iq2_s": 2.5625, "q2_k": 2.625, "iq3_xxs": 3.0625, "iq3_s": 3.4375, "q3_k": 3.4375, "iq4_xs": 4.25, "q4_k": 4.5, "q5_k": 5.5, "q6_k": 6.5625, "q8_0": 8.5}
MIXES = {"N1": "wiki and code count the same", "N2": "as N1, but only half way from the old prices", "N3": "code only"}


def groups():
    out = [(f"{d}-{h}", lambda L, k, d=d, h=h: L in DEPTH[d] and k.startswith(h)) for h in ("attn", "ffn") for d in DEPTH]
    return out + [(k, lambda L, kind, k=k: kind == k) for k in KINDS]


def lay(n): m = RX.match(n); return int(m[1]), m[2]


def read_lines(p): return {l.split("$=")[0].lstrip("^").replace("\\", ""): l.strip().split("$=")[1] for l in open(p) if "$=" in l}


def read_tables(paths):
    out = {}
    for p in paths:
        for l in open(p):
            if l.strip() and l[0] != "#":
                n, t, b, d = l.rstrip("\r\n").split("\t")[:4]
                if RX.match(n): out.setdefault(n, {})[t.lower()] = (int(b), float(d))
    return out


def size(opts, t): b, _ = opts["q8_0"]; return round(b / 8.5 * BITS[t])


def price(opts, t):
    """A type's drift for one tensor. The tables lack IQ2_XS and the K types under 5 bits; those sit between their neighbours by size, on a log scale."""
    if t in opts: return opts[t][1]
    b = size(opts, t); o = sorted(opts.values())
    for (b0, d0), (b1, d1) in zip(o, o[1:]):
        if b0 <= b <= b1: w = (b - b0) / (b1 - b0); return math.exp((1 - w) * math.log(d0) + w * math.log(d1))
    sys.exit(f"glimsplit: no price for {t}")


def read_kld(p):
    r = {}
    for l in open(p):
        f = l.rstrip("\n").split("\t")
        if l.strip() and l[0] != "#" and len(f) >= 3: r[f[0]] = (float(f[1]), float(f[2]), float(f[3] or 0))
    return r


def said(T, X):
    """{group: drift the tables add when the group goes from Xylolabs' types to IQ2_XXS}, and the same tensor by tensor"""
    one = {n: price(T[n], "iq2_xxs") - price(T[n], X[n]) for n in T}
    return one, {g: sum(d for n, d in one.items() if f(*lay(n))) for g, f in groups()}


def factors(one, real):
    """{(depth and half, kind): scale} so that the scaled prices add up to what the groups really cost. First by depth and half, then by kind, again until it
    settles. A kind that was not measured keeps the scale its depths give it."""
    cells = {}
    for n, d in one.items():
        L, k = lay(n); g = next(f"{a}-{k[:4].rstrip('_')}" for a, r in DEPTH.items() if L in r); cells[(g, k)] = cells.get((g, k), 0) + d
    f = {c: 1.0 for c in cells}
    for h in ("attn", "ffn"):   # the two ways of cutting one half must have the same sum: the kinds are put on the depths' sum
        ds = [g for g in {c[0] for c in cells} if g.endswith(h)]; ks = [k for k in KINDS if k.startswith(h) and k in real]
        if any(g not in real for g in ds): sys.exit("glimsplit: a depth group has no score")
        for _ in range(200):
            for g in ds:
                s = sum(cells[c] * f[c] for c in cells if c[0] == g)
                if s > 0:
                    for c in cells:
                        if c[0] == g: f[c] *= real[g] / s
            now = {k: sum(cells[c] * f[c] for c in cells if c[1] == k) for k in ks}; tot = sum(real[k] for k in ks)
            if len(ks) > 1 and tot > 0 and min(now.values()) > 0:
                for k in ks:
                    for c in cells:
                        if c[1] == k: f[c] *= (real[k] / tot) / (now[k] / sum(now.values()))
        for g in ds:   # end on the depths, which are the bigger and better measured groups
            s = sum(cells[c] * f[c] for c in cells if c[0] == g)
            if s > 0:
                for c in cells:
                    if c[0] == g: f[c] *= real[g] / s
    return f


def cell(n): L, k = lay(n); return next(f"{a}-{k[:4].rstrip('_')}" for a, r in DEPTH.items() if L in r), k


def plan(out, budget, tables):
    sys.path.insert(0, os.environ["BITS_PICK_DIR"]); from bits_pick import clean_ladder, pick
    here = os.path.dirname(os.path.abspath(__file__)); T = read_tables(tables); X = read_lines(os.path.join(here, "types/XYLO.lines")); one, pred = said(T, X)
    if set(T) != set(X): sys.exit("glimsplit: the tables and Xylolabs' list hold other tensors")
    scale, rows = {}, []
    K = {t: read_kld(os.path.join(out, t, "kld.tsv")) for t in ("kld", "kld-code")}
    for t, k in K.items():
        base, own = k["XYLO"], k["PLAN-3"][0]; real = {}
        for g in pred:
            if g in k: real[g] = max(k[g][0] - base[0], 0.05 * pred[g], 1e-5)   # a cost lost in the noise counts as a twentieth of what the tables said, never as free
        scale[t] = {c: v / own for c, v in factors(one, real).items()}   # in units of our own file's drift, so wiki and code can be added
        rows += [(t, g, pred[g], k[g][0] - base[0]) for g in pred if g in k]
    with open(os.path.join(out, "split.tsv"), "w") as f:
        f.write("# text\tgroup\ttables said\tmeasured\tmeasured / said\n"); print(f"{'group':12} {'tables said':>11}  {'wiki':>8} {'ratio':>6}  {'code':>8} {'ratio':>6}")
        for t, g, p, r in rows: f.write(f"{t}\t{g}\t{p:.6f}\t{r:.6f}\t{r / p:.4f}\n")
    by = {(t, g): r for t, g, p, r in rows}
    for g in pred:
        if ("kld", g) in by: print(f"{g:12} {pred[g]:11.4f}  {by['kld', g]:8.4f} {by['kld', g] / pred[g]:6.2f}  {by['kld-code', g]:8.4f} {by['kld-code', g] / pred[g]:6.2f}")
    mean = {c: (scale["kld"][c] + scale["kld-code"][c]) / 2 for c in scale["kld"]}
    old = sum(mean[cell(n)] * d for n, d in one.items()) / sum(one.values())   # the old prices, on the same total
    use = {"N1": mean, "N2": {c: math.sqrt(v * old) for c, v in mean.items()}, "N3": scale["kld-code"]}; own = read_lines(os.path.join(here, "types/PLAN-3.lines"))
    cost = lambda types, f: sum(price(T[n], t) * f[cell(n)] for n, t in types.items())
    for name, f in use.items():
        parts = [{"name": n, "fixed": None, "ladder": clean_ladder([{"type": t, "bytes": size(T[n], t), "err": price(T[n], t) * f[cell(n)]} for t in BITS if t not in ("q2_k", "q3_k")])} for n in sorted(T)]
        used = pick(parts, budget); types = {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts}
        if used > budget: sys.exit("glimsplit: over the budget")
        with open(os.path.join(out, name + ".lines"), "w") as o: o.writelines("^" + re.escape(n).replace("\\_", "_") + "$=" + t + "\n" for n, t in types.items())
        gb = lambda h, ty: sum(size(T[n], t) for n, t in ty.items() if lay(n)[1].startswith(h)) / 1e9
        print(f"{name} ({MIXES[name]}): attention {gb('attn', types):.2f} GB, feed-forward {gb('ffn', types):.2f} GB (ours {gb('attn', own):.2f} and {gb('ffn', own):.2f}, Xylolabs {gb('attn', X):.2f} and {gb('ffn', X):.2f}); "
              f"priced at {100 * cost(types, f) / cost(own, f):.0f}% of ours, Xylolabs' mix at {100 * cost(X, f) / cost(own, f):.0f}%")


def report(out):
    W, C = (read_kld(os.path.join(out, t, "kld.tsv")) for t in ("kld", "kld-code")); o = "PLAN-3"
    note = {"PLAN-3": "our published types, unrounded", "XYLO": "Xylolabs' types, unrounded", "HEAD5": "ours with a Q5_K output layer", **MIXES}
    print(f"{'mix':8}{'wiki KLD':>9} {'vs ours':>8} {'top':>6}   {'code KLD':>8} {'vs ours':>8} {'top':>6}")
    done = [n for n in note if n in W and n in C]
    for n in done: print(f"{n:8}{W[n][0]:9.4f} {100 * W[n][0] / W[o][0] - 100:+7.1f}% {W[n][2]:5.1f}%   {C[n][0]:8.4f} {100 * C[n][0] / C[o][0] - 100:+7.1f}% {C[n][2]:5.1f}%   {note[n]}")
    a, b = W[o][0], C[o][0]; same = abs(a / 0.080175 - 1) < 0.05 and abs(b / 0.055580 - 1) < 0.05
    print(f"PLAN-3 was 0.0802 and 0.0556 in the first 3-bit run: " + ("the same test" if same else "NOT THE SAME; compare inside this run only"))
    print(f"Xylolabs' published file (its own rounding) scored 0.0644 and 0.0505: its rounding takes {100 - 100 * 0.064387 / W['XYLO'][0]:.0f}% off its types on wiki, {100 - 100 * 0.050486 / C['XYLO'][0]:.0f}% on code; ours took 15% and added 2%")
    new = [n for n in MIXES if n in done]
    if not new: print("VERDICT: no new mix was scored"); return
    s = lambda n: (W[n][0] / a + C[n][0] / b) / 2; best = min(new, key=s)
    print(f"VERDICT: the best new mix is {best}, {100 * s(best) - 100:+.1f}% against our types and {100 * s(best) / s('XYLO') - 100:+.1f}% against Xylolabs' (wiki and code together, before rounding)")
    json.dump({"best": best, "wiki": W[best], "code": C[best], "score_vs_ours": s(best), "xylo_vs_ours": s("XYLO")}, open(os.path.join(out, "best.json"), "w"), indent=1)


def main():
    what, *a = sys.argv[1:]
    if what == "probes":
        for g, _ in groups():
            if "-" in g:
                d, h = g.split("-"); print(f"{g}\t^blk\\.({'|'.join(map(str, DEPTH[d]))})\\.{h}_(gate|k|output|q|v|down|up)\\.weight$")
            else: print(f"{g}\t^blk\\.[0-9]+\\.{g}\\.weight$")
    elif what == "check":
        import gguf
        want = read_lines(a[0]); got = {t.name: t.tensor_type.name.lower() for t in gguf.GGUFReader(a[1]).tensors}; want["output.weight"] = a[2]
        bad = [(n, t, got.get(n)) for n, t in want.items() if got.get(n) != t]
        if bad: sys.exit(f"{os.path.basename(a[1])}: {len(bad)} tensors at another type than asked, e.g. {bad[:3]}")
        print(f"{os.path.basename(a[1])}: {os.path.getsize(a[1])} bytes, every planned tensor at its type")
    elif what == "plan": plan(a[0], int(a[1]), a[2:])
    elif what == "report": report(a[0])
    else: sys.exit(__doc__)


if __name__ == "__main__": main()
