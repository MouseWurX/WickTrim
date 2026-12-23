#!/usr/bin/env python3
"""regtypes.py lines TYPES.txt OUT          llama-quantize --tensor-type-file lines from a published file's list (name, type)
regtypes.py check TYPES.txt FILE.gguf       every tensor of FILE at the type the list says; exits 1 if not

The lists were read from the headers of our published Qwen 4 Uncensored files, tensor by tensor, so the new files get the same plan and
the same sizes. Types llama-quantize leaves alone (F32, F16, BF16) are not asked for, only checked."""
import re, sys

what, lst, other = sys.argv[1:]
want = dict(l.rstrip("\n").split("\t") for l in open(lst) if l.strip())
if what == "lines":
    keep = {n: t for n, t in want.items() if t not in ("f32", "f16", "bf16")}
    open(other, "w").write("".join("^" + re.escape(n).replace("\\_", "_") + "$=" + t + "\n" for n, t in keep.items())); print(f"{other}: {len(keep)} tensors")
else:
    import gguf
    got = {t.name: t.tensor_type.name.lower() for t in gguf.GGUFReader(other).tensors}
    bad = [(n, want.get(n), got.get(n)) for n in sorted(set(want) | set(got)) if want.get(n) != got.get(n)]
    if bad: sys.exit(f"{other}: {len(bad)} of {len(want)} tensors are not at the published type, e.g. {bad[:4]}")
    import os; size = os.path.getsize(other); should = sum(int(t.n_bytes) for t in gguf.GGUFReader(other).tensors)
    if not should <= size <= should + 2e8: sys.exit(f"{other}: {size} bytes on disk, {should} in its tensors")
    print(f"{other}: all {len(want)} tensors at the planned types, {size / 1e9:.2f} GB")
