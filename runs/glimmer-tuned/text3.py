#!/usr/bin/env python3
"""text3.py WIKI_TRAIN BOB_APP OUT SOURCE...: the text the rounding reads: a third wikitext-2 train, a third Bob's source (JavaScript, Python, shell, notes), a third C and
C++ from the SOURCE folders (curl, fmt). Glimmer's first rounding had no C or C++ in its text and gained nothing on code. The code test is Lamplight's own C and C++; none of it is
read here. Files are taken in a fixed shuffled order, so every run reads the same text."""
import os, random, sys

wiki, app, out, *src = sys.argv[1:]; N = 60000


def files(d, ends):
    r = []
    for p, ds, fs in os.walk(d):
        ds.sort()
        if any(x in p for x in ("node_modules", "/docs/changelog", "/.git", "/tests", "/test")): continue
        r += [os.path.join(p, f) for f in sorted(fs) if f.endswith(ends)]
    return r


def pieces(ps):
    random.Random(7).shuffle(ps); t = []
    for p in ps:
        s = open(p, encoding="utf-8", errors="replace").read()
        if len(s) < 200000: t.append(s)
    t = "\n\n".join(t); return [t[i:i + N] for i in range(0, len(t), N)]


w = open(wiki, encoding="utf-8").read(); W = [w[i:i + N] for i in range(0, len(w), N)]
C = pieces(files(app, (".js", ".mjs", ".py", ".sh", ".md", ".html"))); S = [pieces(files(d, (".c", ".cc", ".cpp", ".h", ".hpp"))) for d in src]; X = [x for p in zip(*S) for x in p]
k = min(len(W), len(C), len(X), 16)
if k < 8: sys.exit(f"text3: only {len(W)}, {len(C)} and {len(X)} pieces")
open(out, "w", encoding="utf-8").write("\n\n".join(x for p in zip(W, C, X) for x in p)); print(f"rounding text: {k} pieces each of wikitext-2 train, Bob's source, and C and C++ from {', '.join(map(os.path.basename, src))}")
