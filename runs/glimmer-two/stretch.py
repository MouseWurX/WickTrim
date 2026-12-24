#!/usr/bin/env python3
"""stretch.py REF.gguf IN.gguf OUT.gguf --lib libggml-base.so: put back the length our learned rounding takes from every row of the 2- and 3-bit weights.

Rounding for the least error leaves a row a little too small, 2 to 14% in our files, the same way in every layer. Each row's block scales are multiplied by one number, so
that (written row . full row) / (full row . full row) = 1. No code changes, so type, size and speed stay. On an older Glimmer 11.5 GB file this took 12% off the
drift; on Cascade (Q2_0 in ffn_down and ffn_up) it added 25 to 37%. Always score a file both ways.
Only 2- and 3-bit types: 4 bits and up are under 1% short, and stretching those gave nothing. Rows that would need more than 30% are left and counted."""
import argparse, ctypes, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor

import gguf, numpy as np

LOW = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "Q2_0"}  # each has one 16-bit scale at the start of a block
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("ref", "file", "out")]; ap.add_argument("--lib", required=True); ap.add_argument("--report"); ap.add_argument("--part", type=float, default=1.0, help="how much of the missing length to put back, 0 to 1"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--types", default=",".join(sorted(LOW))); a = ap.parse_args()
G = ctypes.CDLL(a.lib); G.ggml_quantize_init.argtypes = [ctypes.c_int]; S = gguf.GGML_QUANT_SIZES; types = set(a.types.split(",")); assert types <= LOW
dims = lambda t: [int(x) for x in t.shape if int(x) > 1]


def floats(t, r0, r1, w):
    """rows r0 to r1 of a tensor as 32-bit floats, by the engine's own code"""
    k = t.tensor_type; n, b = S[k]; rs = w // n * b; raw = np.ascontiguousarray(np.asarray(t.data).reshape(-1).view(np.uint8)[r0 * rs:r1 * rs])
    if k.name == "BF16": return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(-1, w)
    if k.name == "F16": return raw.view(np.float16).astype(np.float32).reshape(-1, w)
    if k.name == "F32": return raw.view(np.float32).reshape(-1, w)
    y = np.empty((r1 - r0, w), np.float32); f = getattr(G, "dequantize_row_" + k.name.lower()); f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]; f.restype = None; f(raw.ctypes.data, y.ctypes.data, y.size); return y


R = {t.name: t for t in gguf.GGUFReader(a.ref).tensors}; F = gguf.GGUFReader(a.file).tensors
todo = [t for t in F if t.name.startswith("blk.") and t.tensor_type.name in types]; lost = [t.name for t in todo if t.name not in R or dims(R[t.name]) != dims(t)]
if not todo or lost: sys.exit(f"stretch: {len(todo)} tensors to do, not in the full model: {lost[:4]}")
if sum(int(R[t.name].n_elements) for t in todo) == 0: sys.exit("stretch: empty")
for k in {t.tensor_type for t in todo} | {R[t.name].tensor_type for t in todo}: G.ggml_quantize_init(int(k))
t0 = time.time(); shutil.copyfile(a.file, a.out); O = np.memmap(a.out, np.uint8, "r+")


def piece(j):
    t, r0, r1 = j; w = int(t.shape[0]); n, b = S[t.tensor_type]; rs = w // n * b
    x = floats(R[t.name], r0, r1, w); y = floats(t, r0, r1, w); xx = np.einsum("ij,ij->i", x, x).astype(np.float64); xy = np.einsum("ij,ij->i", x, y).astype(np.float64)
    c = np.where(xy > 0, xx / np.maximum(xy, 1e-30), 1.0); bad = (c > 1.3) | (c < 0.8) | (xx == 0); c[bad] = 1.0; c = 1 + a.part * (c - 1)
    q = np.array(np.asarray(t.data).reshape(-1).view(np.uint8)[r0 * rs:r1 * rs]).reshape(r1 - r0, w // n, b); d = q[:, :, :2].copy().view(np.float16).astype(np.float32); e = (d * c[:, None, None].astype(np.float32)).astype(np.float16)
    e = np.where(np.isfinite(e), e, d.astype(np.float16)); q[:, :, :2] = e.view(np.uint8); at = t.data_offset + r0 * rs; O[at:at + (r1 - r0) * rs] = q.reshape(-1)
    return t.name, float(xx.sum()), float(xy.sum()), float((xy * c).sum()), int(bad.sum())


jobs = []
for t in todo:
    w = int(t.shape[0]); rows = int(t.n_elements) // w; step = max(1, (1 << 24) // w); jobs += [(t, r, min(rows, r + step)) for r in range(0, rows, step)]
A = {t.name: [0.0, 0.0, 0.0, 0] for t in todo}; last = t0
with ThreadPoolExecutor(a.threads) as ex:
    for i, (n, xx, xy, z, b) in enumerate(ex.map(piece, jobs), 1):
        A[n][0] += xx; A[n][1] += xy; A[n][2] += z; A[n][3] += b
        if time.time() - last > 20: last = time.time(); print(f"stretch: {i} of {len(jobs)} pieces, {last - t0:.0f} s", flush=True)
O.flush(); rep = [{"name": t.name, "type": t.tensor_type.name, "weights": int(t.n_elements), "kept": A[t.name][1] / A[t.name][0], "now": A[t.name][2] / A[t.name][0], "rows_left": A[t.name][3]} for t in todo]
if a.report: json.dump(rep, open(a.report, "w"), indent=0)
W = {k: [r for r in rep if r["type"] == k] for k in sorted({r["type"] for r in rep})}; m = lambda v, k: sum(r[k] * r["weights"] for r in v) / sum(r["weights"] for r in v)
print(f"{os.path.basename(a.out)}: stretched {sum(r['weights'] for r in rep) / 1e9:.1f} billion weights, {sum(r['rows_left'] for r in rep)} rows left; length kept: " + ", ".join(f"{k} {m(v, 'kept'):.3f} -> {m(v, 'now'):.3f}" for k, v in W.items()) + f"; {time.time() - t0:.0f} s")
