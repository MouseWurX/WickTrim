#!/usr/bin/env python3
"""Write a GGUF from finished matrices, one at a time, without ever making the full-size file.

    write_gguf.py TEMPLATE OUT.gguf --types TYPES.txt --store FOLDER [--take OTHER.gguf=REGEX] [--apart REGEX]

TEMPLATE is any GGUF of the same model, on disk or behind a link: the settings, the tokenizer, and the names and shapes of
the matrices come from it. They are written in llama-quantize's order, so a file of the same types is the same to the byte. TYPES.txt is a plan as plain_plan.py writes it (REGEX=type, the first match counts, like
llama-quantize). A matrix the plan leaves at the type it has in TEMPLATE is copied from there. Every other one has to be ready:

    FOLDER/<matrix name>.<type>.npy    its bytes, uint8, as iq_round.py or llama.cpp left them
    --take OTHER.gguf=REGEX            or a matrix of that name and type in another GGUF (the last match wins)

Nothing is squeezed here. All that is missing is listed before the first byte is written. --apart puts the matrices that match
in a second piece, so that a big word table can stay in ordinary memory or be shared by several files.
"""

import argparse
import collections
import os
import re
import struct
import sys
import time

import numpy as np

from rival_gguf import TYPES, Gguf, row_bytes, tensor_bytes

SPLIT = ("split.no", "split.count", "split.tensors.count")
UINT16, UINT32, INT32, STRING = 2, 4, 5, 8
# general.file_type: what a file says it mostly is, as in llama.h
FILE_TYPES = {
    "F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 7, "Q5_0": 8, "Q2_K": 10, "Q3_K_S": 11, "Q3_K_M": 12, "Q3_K_L": 13, "Q4_K_S": 14,
    "Q4_K_M": 15, "Q5_K_S": 16, "Q5_K_M": 17, "Q6_K": 18, "IQ2_XXS": 19, "IQ2_XS": 20, "Q2_K_S": 21, "IQ3_XS": 22,
    "IQ3_XXS": 23, "IQ1_S": 24, "IQ4_NL": 25, "IQ3_S": 26, "IQ3_M": 27, "IQ2_S": 28, "IQ2_M": 29, "IQ4_XS": 30, "IQ1_M": 31,
    "BF16": 32, "MXFP4": 38,
}  # fmt: skip


def text(s):
    b = s.encode("utf-8", "surrogateescape")
    return struct.pack("<Q", len(b)) + b


def setting(key, kind, value):
    form = {UINT16: "<H", UINT32: "<I", INT32: "<i"}
    return text(key) + struct.pack("<I", kind) + (text(value) if kind == STRING else struct.pack(form[kind], value))


def read_types(path):
    """[(regex, TYPE)] out of a --tensor-type-file"""
    out = []
    with open(path, encoding="utf-8") as f:
        for word in f.read().split():
            rx, _, t = word.rpartition("=")
            if not rx or t.upper() not in TYPES:
                raise SystemExit(f"write_gguf: {path}: {word} is not REGEX=type")
            out.append((re.compile(rx), t.upper()))
    return out


def stored(folder, name, kind):
    return os.path.join(folder, f"{name}.{kind}.npy")


def find(tensors, plan, store, takes):
    """[(Tensor, type, where it comes from)]: None for the template, a path, or a Gguf. Stops with the list of all that is wrong"""
    out, wrong, used = [], [], set()
    for t in tensors:
        hit = next((i for i, (rx, _) in enumerate(plan) if rx.search(t.name)), None)
        kind = t.type if hit is None else plan[hit][1]
        used.add(hit)
        try:
            n = tensor_bytes(kind, t.shape)
        except ValueError as e:
            wrong.append(f"{t.name}: {e}")
            continue
        src = None
        for g, rx in takes:
            o = g.tensors.get(t.name)
            if rx.search(t.name) and o and o.type == kind and o.bytes == n and o.shape[0] == t.shape[0]:
                src = g
        path = stored(store, t.name, kind) if store else ""
        if path and os.path.isfile(path):
            a = np.load(path, mmap_mode="r")
            if a.dtype != np.uint8 or a.size != n or a.shape[-1] != row_bytes(kind, t.shape[0]):
                wrong.append(f"{t.name}: {os.path.basename(path)} holds {a.dtype} {list(a.shape)}, not {n} bytes in rows of {row_bytes(kind, t.shape[0])}")
                continue
            src = path
        if src is None and kind != t.type:
            wrong.append(f"{t.name}: no {kind} version of it (it is {t.type} in the template)")
            continue
        out.append((t, kind, src))
    wrong += [f"{rx.pattern}={k}: no matrix matches" for i, (rx, k) in enumerate(plan) if i not in used]
    if wrong:
        more = f"\n  and {len(wrong) - 20} more" if len(wrong) > 20 else ""
        raise SystemExit("write_gguf: can't write this file:\n  " + "\n  ".join(wrong[:20]) + more)
    return out


def quantize_order(name):
    """llama-quantize's order (llama-model-loader.h, weight_name_comparer): by layer, the rest first, then by name"""
    m = re.match(r"blk\.(-?\d+)\.", name)
    return (int(m[1]) if m else -1, name.encode())


def data(t, src, template):
    if isinstance(src, str):
        a = np.load(src, mmap_mode="r").reshape(-1)
        for i in range(0, a.size, 32 << 20):
            yield a[i : i + (32 << 20)].tobytes()
    else:
        yield from (src or template).chunks(t.name)


def piece(path, settings, use, template, say):
    """one file, under another name until it is whole"""
    al = template.alignment
    pad = lambda n: b"\0" * (-n % al)
    index, off = b"", 0
    for t, kind, _ in use:
        n = tensor_bytes(kind, t.shape)
        dims = [*t.shape, *[1] * (4 - len(t.shape))]  # llama-quantize writes all four
        index += text(t.name) + struct.pack("<I4QIQ", 4, *dims, TYPES[kind][0], off)
        off += n + -n % al
    with open(path + ".part", "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(use), len(settings)) + b"".join(settings) + index)
        f.write(pad(f.tell()))
        told = time.time()
        for i, (t, kind, src) in enumerate(use, 1):
            n = 0
            for b in data(t, src, template):
                f.write(b)
                n += len(b)
            if n != tensor_bytes(kind, t.shape):
                raise SystemExit(f"write_gguf: {t.name} came with {n} bytes, not {tensor_bytes(kind, t.shape)}")
            f.write(pad(n))
            if time.time() - told >= 20:
                told = time.time()
                say(f"write_gguf: {i} of {len(use)} matrices, {f.tell() / 1e9:.1f} GB")
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".part", path)


def write(template, out, plan, store="", takes=(), apart=None, name=None, file_type=None, drop=None, say=lambda s: print(s, file=sys.stderr, flush=True)):
    """-> ([paths], {type: how many matrices}). template: a Gguf; plan: [(regex, TYPE)]; takes: [(Gguf, regex)]"""
    use = sorted(find(template.tensors.values(), plan, store, takes), key=lambda u: quantize_order(u[0].name))
    gone = {*SPLIT, "general.quantization_version", "general.file_type"}
    if name is not None:
        gone.add("general.name")
    settings = [b for k, b in template.stored.items() if k not in gone and not (drop and re.search(drop, k))]
    if name is not None:
        settings.append(setting("general.name", STRING, name))
    settings.append(setting("general.quantization_version", UINT32, 2))
    ftype = FILE_TYPES[file_type] if file_type else template.settings.get("general.file_type")
    if ftype is not None:
        settings.append(setting("general.file_type", UINT32, ftype))
    parts = [use]
    if apart:
        parts = [[u for u in use if not re.search(apart, u[0].name)], [u for u in use if re.search(apart, u[0].name)]]
        if not all(parts):
            raise SystemExit(f"write_gguf: --apart {apart} matches {'every' if not parts[0] else 'no'} matrix")
    paths = [out]
    if len(parts) > 1:
        stem = re.sub(r"\.gguf$", "", out)
        paths = [f"{stem}-{i + 1:05d}-of-{len(parts):05d}.gguf" for i in range(len(parts))]
    ours = {os.path.realpath(p) for p in paths}
    for g in [template, *[g for g, _ in takes]]:
        if ours & {os.path.realpath(f.path) for f in g.files}:
            raise SystemExit("write_gguf: OUT must be a new file")
    for i, (path, p) in enumerate(zip(paths, parts)):
        split = [setting("split.no", UINT16, i), setting("split.count", UINT16, len(parts)), setting("split.tensors.count", INT32, len(use))]
        piece(path, (settings if i == 0 else []) + (split if len(parts) > 1 else []), p, template, say)
    return paths, collections.Counter(kind for _, kind, _ in use)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template")
    ap.add_argument("out")
    ap.add_argument("--types", required=True)
    ap.add_argument("--store", default="")
    ap.add_argument("--take", action="append", default=[])
    ap.add_argument("--apart", help="these matrices go in a second piece")
    ap.add_argument("--name", help="general.name; the template's if left out")
    ap.add_argument("--file-type", choices=FILE_TYPES, help="what the file says it mostly is; the template's if left out")
    ap.add_argument("--drop", help="leave out the settings that match, such as another maker's name")
    a = ap.parse_args()
    if any("=" not in t for t in a.take):
        ap.error("--take wants OTHER.gguf=REGEX")
    takes = [(Gguf(p), re.compile(rx)) for p, rx in (t.split("=", 1) for t in a.take)]
    paths, types = write(Gguf(a.template), a.out, read_types(a.types), a.store, takes, a.apart, a.name, a.file_type, a.drop)
    print(f"write_gguf: {', '.join(map(os.path.basename, paths))}: {sum(map(os.path.getsize, paths))} bytes; " + ", ".join(f"{k} {v}" for k, v in sorted(types.items())))


if __name__ == "__main__":
    main()
