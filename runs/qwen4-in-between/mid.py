#!/usr/bin/env python3
"""mid.py (Dec 23 2026): the files of q4mid.sh. plans/SIZE.tsv: tensor, type, where it comes from ("3" and "4": our published IQ3_XXS and IQ4_XS
files, already rounded; "new": written and rounded in this run). plans/stock-SIZE.tsv: tensor, type, as llama-quantize itself picks them
(read from its --dry-run on this model with our importance matrix).

  mid.py jobs                               the pieces to write and round, TYPE-BAND, a band is 8 layers
  mid.py names JOB OUT.lines                a piece's tensors: llama-quantize --tensor-type-file lines
  mid.py slice REF OUT.gguf X.lines         only those tensors of the BF16 brain, header kept, so llama-quantize reads it as the brain
  mid.py takes SIZE|stock-SIZE DIR          gguf_mix.py's --take arguments, one a line
  mid.py check SIZE|stock-SIZE FILE BASE    every planned tensor at its type, every other as in BASE; prints the sizes for sizes.tsv"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); SIZES = ("29", "27", "25", "24"); BAND = 8
# the order the pieces are rounded in: if time runs out, the ones the fewest files use are left
TYPES = ("IQ3_XXS", "IQ2_S", "IQ3_S", "IQ2_XXS")


def plan(s):
    rows = [l.rstrip("\n").split("\t") for l in open(f"{HERE}/plans/{s}.tsv")]
    return {r[0]: (r[1], r[2] if len(r) > 2 else "stock") for r in rows}


layer = lambda n: int(n.split(".")[1])
def pieces():
    out = {}
    for s in SIZES:
        for n, (t, src) in plan(s).items():
            if src == "new": out.setdefault((t, layer(n) // BAND), set()).add(n)
    return out


def job(j):
    """TYPE-BAND of the rounded pool, or stock-SIZE-BAND: {tensor: type}"""
    a, b = j.rsplit("-", 1); b = int(b)
    if a.startswith("stock-"): return {n: t for n, (t, _) in plan(a).items() if layer(n) // BAND == b}
    return {n: a for n in pieces()[(a, b)]}


rx = lambda ns: "^(" + "|".join(re.escape(n) for n in sorted(ns)) + ")$"


def cut(ref, out, names):
    """REF's header and only these tensors"""
    import gguf, numpy as np
    R = gguf.GGUFReader(ref); raw = np.memmap(ref, mode="r"); start = min(int(t.field.offset) for t in R.tensors); al = int(R.alignment); use = [t for t in R.tensors if t.name in names]
    if len(use) != len(names): sys.exit(f"mid: {ref} has {len(use)} of {len(names)} tensors")
    pad = lambda n: -n % al; off = 0
    with open(out + ".part", "wb") as f:
        h = bytearray(raw[:start].tobytes()); h[8:16] = np.uint64(len(use)).tobytes(); f.write(h)
        for t in use:
            nm = t.name.encode(); ne = [int(x) for x in t.shape]
            f.write(np.uint64(len(nm)).tobytes() + nm + np.uint32(len(ne)).tobytes() + np.array(ne, np.uint64).tobytes() + np.uint32(int(t.tensor_type)).tobytes() + np.uint64(off).tobytes()); off += int(t.n_bytes) + pad(int(t.n_bytes))
        f.write(b"\0" * pad(f.tell()))
        for t in use: t.data.tofile(f); f.write(b"\0" * pad(int(t.n_bytes)))
    os.replace(out + ".part", out)


def main():
    what, *a = sys.argv[1:]
    if what == "jobs":
        p = pieces(); print(*[f"{t}-{b}" for t in TYPES for b in sorted(b for (u, b) in p if u == t)], sep="\n")
        if {t for t, _ in p} != set(TYPES): sys.exit(f"mid: types {sorted({t for t, _ in p})}")
    elif what == "names": open(a[1], "w").write("".join("^" + re.escape(n).replace("\\_", "_") + "$=" + t.lower() + "\n" for n, t in sorted(job(a[0]).items())))
    elif what == "slice": cut(a[0], a[1], {l.split("$=")[0][1:].replace("\\", "") for l in open(a[2])})
    elif what == "takes":
        s, d = a; P = plan(s); by = {}
        for n, (t, src) in P.items():
            f = f"{d}/{s}-{layer(n) // BAND}.gguf" if src == "stock" else f"{d}/PAGE-{src}.gguf" if src != "new" else f"{d}/R-{t}-{layer(n) // BAND}.gguf"
            by.setdefault(f, []).append(n)
        for f, ns in by.items():
            if f.endswith("/PAGE-3.gguf"): continue  # the file the others are put into
            if not os.path.exists(f):
                f = f.replace("/R-", "/P-")  # not rounded in time: ordinary rounding
                if not os.path.exists(f): sys.exit(f"mid: no {f}")
            print("--take"); print(f + "=" + rx(ns))
    elif what == "check":
        import gguf
        s, f, base = a; T = gguf.GGUFReader(f).tensors; got = {t.name: t.tensor_type.name for t in T}; B = {t.name: t.tensor_type.name for t in gguf.GGUFReader(base).tensors}; P = plan(s)
        bad = [(n, P[n][0] if n in P else B[n], got.get(n)) for n in B if got.get(n) != (P[n][0] if n in P else B[n])]
        if bad or set(got) != set(B): sys.exit(f"mid: {f}: {len(bad)} tensors at the wrong type, e.g. {bad[:3]}")
        by = lambda g: sum(int(t.n_bytes) for t in T if g(t.name)); last = max(int(t.name.split(".")[1]) for t in T if t.name.startswith("blk.")); n = os.path.getsize(f)
        table = by(lambda x: x.startswith("per_layer_token_embd")); emb = by(lambda x: x == "token_embd.weight"); draft = by(lambda x: x.startswith(f"blk.{last}.")) if any(f"blk.{last}.nextn" in x for x in got) else 0
        print(f"{n / 1e9:.3f}\t{(n - table) / 1e9:.3f}\t{(n - table - emb - draft) / 1e9:.3f}")
    else: sys.exit(f"mid: {what}?")


if __name__ == "__main__": main()
