#!/usr/bin/env python3
"""join.py BASE OUT TAKES.txt PLAN.json DIR SCRIPTS: puts one GGUF together from pieces of finished files (gguf_mix.py) and checks it against the plan.
TAKES.txt has a line NAME.gguf=REGEX per piece, NAME in DIR. gguf_mix.py reads a file's whole index again for every --take, about 24 s each for NemoChonk; with 55 of
them the ladder sat silent for over 15 minutes and was stopped (Dec 23). Here all pieces of one file are one take, a line is printed every 20 s, and if
nothing is written for STALL seconds after the indexes are read it stops."""
import json, os, re, sys, threading, time

base, out, takes, plan, d, scripts = sys.argv[1:]; sys.path.insert(0, scripts)
import gguf, gguf_mix

T = {}; STALL = int(os.environ.get("STALL", "300")); P = json.load(open(plan))
for l in open(takes):
    f, rx = l.strip().split("=", 1); T.setdefault(f, []).append(rx)
t0, done = time.time(), threading.Event()


def beat():
    last, at = -1, time.time()
    while not done.wait(20):
        n = os.path.getsize(out + ".part") if os.path.exists(out + ".part") else 0
        if n != last: last, at = n, time.time()
        print(f"join: {n / 1e9:.1f} of {P['bytes'] / 1e9:.1f} GB after {time.time() - t0:.0f} s" + ("" if n else ", reading the indexes"), flush=True)
        if time.time() - at > STALL: print(f"join: nothing written for {STALL} s, stopping", flush=True); os._exit(3)


threading.Thread(target=beat, daemon=True).start()
print(f"join: {sum(map(len, T.values()))} pieces from {len(T)} files", flush=True)
gguf_mix.mix(base, out, [(os.path.join(d, f), "|".join(f"(?:{x})" for x in r)) for f, r in T.items()])
got = {t.name: t for t in gguf.GGUFReader(out).tensors}; done.set()
bad = [n for n, ty in P["tensors"].items() if n not in got or got[n].tensor_type.name != ty]
if bad: sys.exit(f"join: {len(bad)} tensors are not what the plan says, {bad[0]} first")
# the plan counts the header as the base has it; a finished file may write each expert tensor with one size less (a trailing 1), 8 bytes a tensor
if abs(os.path.getsize(out) - P["bytes"]) > 4096: sys.exit(f"join: {os.path.getsize(out)} bytes, the plan says {P['bytes']}")
# the pieces themselves: every tensor byte for byte what its source holds
import numpy as np
S = {f: {t.name: t for t in gguf.GGUFReader(os.path.join(d, f)).tensors} for f in T}; B = {t.name: t for t in gguf.GGUFReader(base).tensors}; n = 0; at = time.time()
for name, t in got.items():
    s = next((S[f][name] for f, r in T.items() if any(re.search(x, name) for x in r)), B[name]); a, b = t.data.reshape(-1).view(np.uint8), s.data.reshape(-1).view(np.uint8)
    if a.size != b.size or not all(np.array_equal(a[i:i + (1 << 26)], b[i:i + (1 << 26)]) for i in range(0, a.size, 1 << 26)): sys.exit(f"join: {name} differs from its source")
    n += a.size
    if time.time() - at > 20: at = time.time(); print(f"join: checked {n / 1e9:.1f} GB", flush=True)
print(f"join: {os.path.basename(out)} is whole: {os.path.getsize(out)} bytes, {len(P['tensors'])} expert tensors as planned, every tensor the same as its source, {time.time() - t0:.0f} s", flush=True)
