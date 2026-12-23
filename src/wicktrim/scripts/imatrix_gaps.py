#!/usr/bin/env python3
"""Which weights does an importance matrix not fully cover?

imatrix_gaps.py --model model.gguf --imatrix imatrix.gguf
Prints one llama-quantize option per line, `--tensor-type ^<name>$=<fallback>`, for every weight that the very low types
(IQ1, IQ2) would refuse: one with no entry in the importance matrix, or an expert tensor with an expert that saw no data.
Those get --fallback (default q2_k, which needs no importance matrix); everything else keeps the type asked for. The
count goes to stderr.
"""

import argparse, sys
import numpy as np
import gguf

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--imatrix", required=True)
ap.add_argument("--fallback", default="q2_k")
ap.add_argument(
    "--down",
    default="",
    help="type for every ffn_down_exps (e.g. q2_0, whose 64-wide blocks fit rows a 256-wide type can't)",
)
ap.add_argument(
    "--partial-ok",
    default="",
    help="regex: an expert tensor it matches with at least one expert seen is not a gap "
    "(llama-quantize gives an unseen expert "
    "weights of all ones and the rest their own data, so the asked type still writes)",
)
a = ap.parse_args()
import re

partial = re.compile(a.partial_ok) if a.partial_ok else None
im = gguf.GGUFReader(a.imatrix)
have = {}
for t in im.tensors:
    if t.name.endswith(".counts"):
        have.setdefault(t.name[:-7], {})["counts"] = np.asarray(t.data).reshape(-1)
    elif t.name.endswith(".in_sum2"):
        have.setdefault(t.name[:-8], {})["sum"] = True
legacy = not have
if legacy:
    sys.exit("imatrix is not in the GGUF format (no .in_sum2/.counts tensors); can't check it")
md = gguf.GGUFReader(a.model)
gaps = []
for t in md.tensors:
    # token_embd and output.weight get their own higher types from llama-quantize; everything else 2D/3D is checked
    if (
        not t.name.endswith(".weight")
        or len(t.shape) < 2
        or t.name in ("token_embd.weight", "output.weight")
        or "norm" in t.name
    ):
        continue
    h = have.get(t.name)
    if not h or "sum" not in h:
        gaps.append((t.name, "no entry"))
        continue
    c = h.get("counts")
    if c is not None and c.size > 1 and (c <= 0).any() and partial and partial.match(t.name) and (c > 0).any():
        print(f"{t.name}: {int((c <= 0).sum())} of {c.size} experts never seen; keeps its asked type", file=sys.stderr)
        continue
    if c is not None and c.size > 1 and (c <= 0).any():
        gaps.append((t.name, f"{int((c <= 0).sum())} of {c.size} experts never seen"))
if a.down:  # at the 256-wide types llama-quantize would drop the 640-wide down experts to iq4_nl (~4.5 bits)
    for t in md.tensors:
        if "ffn_down_exps" in t.name:
            print(f"--tensor-type\n^{t.name.replace('.', chr(92) + '.')}$={a.down}")
    gaps = [(n, w) for n, w in gaps if "ffn_down_exps" not in n]
for n, why in gaps:
    # an expert tensor is most of the file: the cheap fallback; any other tensor is small: q8_0 keeps it at full quality
    # embeddings are looked up a row at a time (no importance matrix ever covers them) and an n-gram table can be most of
    # a file: a type that fits their narrow rows, at about the size llama-quantize itself gives them
    print(
        f"--tensor-type\n^{n.replace('.', chr(92) + '.')}$={'q4_0' if 'token_embd' in n else a.fallback if '_exps' in n else 'q8_0'}"
    )
print(
    f"{len(gaps)} tensor(s) not fully covered: "
    + "; ".join(f"{n} ({w})" for n, w in gaps[:20])
    + (" ..." if len(gaps) > 20 else ""),
    file=sys.stderr,
)
