#!/usr/bin/env python3
"""glimsplit.py: how Glimmer's old, calculated prices were scaled to twelve measured groups. glimplan.py uses it to check the published plan.

The calculated tables say how a layer's drift is shared among its matrices. Nobody had checked that share. Here the matrices are split two ways: by depth
and half (front, middle and back third; attention or feed-forward), and by kind (attn_q, ffn_down ...). Each group went to IQ2_XXS alone, from Xylolabs'
mix. The prices are then scaled, depth and kind in turn, until they add up to every measured cost. New files are planned from part_sweep.py's tests of
every part instead."""
import math, re, sys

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


def as_table(prices): return {n: {t.lower(): v for t, v in o.items()} for n, o in prices.items() if RX.match(n)}
