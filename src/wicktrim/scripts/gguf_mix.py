#!/usr/bin/env python3
"""Write a GGUF whose tensors come from several files of the same model.

    gguf_mix.py BASE.gguf OUT.gguf --take OTHER.gguf=REGEX [--take ...]
    gguf_mix.py BASE.gguf OUT.gguf --one-output      leave out an output layer that is a copy of the word embeddings

Every tensor of BASE is copied as it is stored, except that one whose name matches a REGEX comes from that OTHER file (the
last match wins). Nothing is quantized again, and the metadata is BASE's. So once a model exists at two types, any mix of
them is a copy: a planned file, one squeezed layer for a price check, or a plain mix to compare with.

--one-output: some models are published with their word embeddings twice, once as the output layer (Qwen3 0.6B). llama.cpp uses the embeddings for both
when there is no output layer in the file, so the second copy only takes room. OUT is not written, and the exit code is 4, when the two differ.
"""

import argparse, os, re, sys, time

import numpy as np


def shape(t):
    """the sizes without trailing ones: llama-quantize drops them and some writers keep them (4096 x 768 x 512 x 1 and
    4096 x 768 x 512 are the same tensor)
    """
    n = [int(x) for x in t.shape]
    while len(n) > 1 and n[-1] == 1:
        n.pop()
    return n


def mix(base, out, takes, drop=()):
    """-> {tensor name: type}. takes: [(path, regex)]. drop: tensors of BASE to leave out"""
    import gguf

    # one read per file, however many pieces come from it: a big vocabulary makes each read take 20 s or more
    read = {}
    for p in dict.fromkeys([base] + [p for p, _ in takes]):
        print(f"gguf_mix: reading the index of {os.path.basename(p)}", file=sys.stderr, flush=True)
        read[p] = gguf.GGUFReader(p)
    B = read[base]
    index = {p: {t.name: t for t in r.tensors} for p, r in read.items()}
    others = [(index[p], re.compile(rx), p) for p, rx in takes]
    names = {t.name for t in B.tensors}
    use, hit = [], [0] * len(takes)
    for t in B.tensors:
        if t.name in drop:
            continue
        s = t
        for i, (ts, rx, p) in enumerate(others):
            if not rx.search(t.name):
                continue
            if t.name not in ts:
                sys.exit(f"gguf_mix: {p} has no {t.name}")
            s = ts[t.name]
            hit[i] += 1
            if shape(s) != shape(t):
                sys.exit(f"gguf_mix: {t.name} has another shape in {p}")
        use.append(s)
    for n, (p, rx) in zip(hit, takes):
        if not n:
            sys.exit(f"gguf_mix: no tensor matches {rx}")
    # the header is BASE's bytes up to its tensor list, so every key stays exactly as it was
    raw = np.memmap(base, mode="r")
    start = min(int(t.field.offset) for t in B.tensors)
    al = int(B.alignment)
    if names - set(drop) != {t.name for t in use}:
        sys.exit("gguf_mix: tensor names differ")
    pad = lambda n: -n % al
    tmp = out + ".part"
    with open(tmp, "wb") as f:
        f.write(raw[:8].tobytes() + np.uint64(len(use)).tobytes() + raw[16:start].tobytes())  # the count of tensors is its third number
        off = 0
        for t in use:
            nm = t.name.encode()
            ne = [int(x) for x in t.shape]
            f.write(
                np.uint64(len(nm)).tobytes()
                + nm
                + np.uint32(len(ne)).tobytes()
                + np.array(ne, np.uint64).tobytes()
                + np.uint32(int(t.tensor_type)).tobytes()
                + np.uint64(off).tobytes()
            )
            off += int(t.n_bytes) + pad(int(t.n_bytes))
        f.write(b"\0" * pad(f.tell()))
        told = time.time()
        for i, t in enumerate(use, 1):
            t.data.tofile(f)
            f.write(b"\0" * pad(int(t.n_bytes)))
            if time.time() - told >= 20:
                told = time.time()
                print(f"gguf_mix: {i} of {len(use)} tensors, {f.tell() / 1e9:.1f} GB", file=sys.stderr, flush=True)
    os.replace(tmp, out)
    return {t.name: t.tensor_type.name for t in use}


def same_twice(path):
    """is the output layer a copy of the word embeddings?"""
    import gguf

    T = {t.name: t for t in gguf.GGUFReader(path).tensors}
    a, b = T.get("token_embd.weight"), T.get("output.weight")
    return a is not None and b is not None and a.tensor_type == b.tensor_type and shape(a) == shape(b) and np.array_equal(a.data, b.data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--take", action="append", default=[])
    ap.add_argument("--one-output", action="store_true")
    a = ap.parse_args()
    takes = [tuple(t.split("=", 1)) for t in a.take]
    if any(os.path.abspath(p) == os.path.abspath(a.out) for p in [a.base] + [t[0] for t in takes]):
        sys.exit("gguf_mix: OUT must be a new file")
    if not takes and not a.one_output:
        ap.error("--take or --one-output")
    if a.one_output and not same_twice(a.base):
        print("gguf_mix: the output layer is not a copy of the word embeddings")
        sys.exit(4)
    ty = mix(a.base, a.out, takes, ["output.weight"] if a.one_output else [])
    c = {}
    for t in ty.values():
        c[t] = c.get(t, 0) + 1
    print(
        f"gguf_mix: {os.path.basename(a.out)}: {os.path.getsize(a.out)} bytes; "
        + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
    )


if __name__ == "__main__":
    main()
