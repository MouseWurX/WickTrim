#!/usr/bin/env python3
"""hintext.py WIKI_TRAIN BOB_APP OUT: the importance matrix's text, the same as in the first 3-bit run (../glimmer-3bit): half wikitext-2 train, half Bob's source"""
import os, sys
wiki = open(sys.argv[1]).read(); code = []
for d, _, fs in os.walk(sys.argv[2]):
    if any(x in d for x in ("node_modules", "/docs/changelog", "/.git")): continue
    for f in sorted(fs):
        if f.endswith((".js", ".mjs", ".py", ".sh", ".md", ".html")):
            t = open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
            if len(t) < 200000: code.append(t)
code = "\n\n".join(code); n = 60000; w = [wiki[i:i + n] for i in range(0, len(wiki), n)]; c = [code[i:i + n] for i in range(0, len(code), n)]
k = min(len(w), len(c), 24)
if k < 12: sys.exit(f"only {k} pieces of each text")
open(sys.argv[3], "w").write("\n\n".join(x for p in zip(w, c) for x in p)); print(f"H_in text: {k} pieces each of wikitext-2 train and Bob's source")
