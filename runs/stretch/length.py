#!/usr/bin/env python3
"""length.py: undo the shrinking our rounding does. No code changes, only the blocks' scales, so the size and the speed stay.

  length.py REF.gguf ROUNDED.gguf OUT.gguf --to full|plain [--im IMATRIX --lib libggml-base.so --rows 16] [--report R.json]

A row's length kept = (written row . full row) / (full row . full row). Rounding for the least error pulls it under 1, by 1 to 7% a matrix on Glimmer; every layer
loses a little and the losses run the same way. This multiplies each row's block scales (d, and dmin of the K types) by one number, so that the row keeps
  full    all of its length
  plain   the length llama-quantize's own rounding keeps in that matrix (measured on ROWS rows, spread out)
Only types with a scale a block of 256 are touched; others, and rows that would need more than 25%, are left and counted."""
import argparse, ctypes, json, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor

import gguf, numpy as np

AT = {"IQ2_XXS": (0,), "IQ2_XS": (0,), "IQ2_S": (0,), "IQ3_XXS": (0,), "IQ3_S": (0,), "IQ4_XS": (0,), "Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,)}  # where the 16-bit scales are
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("ref", "file", "out")]; ap.add_argument("--to", choices=("full", "plain"), required=True)
ap.add_argument("--im"); ap.add_argument("--lib"); ap.add_argument("--rows", type=int, default=16); ap.add_argument("--report"); ap.add_argument("--match", default="blk."); ap.add_argument("--threads", type=int, default=8); a = ap.parse_args()


def full(t, r0, r1):
    w = int(t.shape[0]); d = np.asarray(t.data).reshape(-1); n = t.tensor_type.name
    if n == "BF16": return (d.view(np.uint16)[r0 * w:r1 * w].astype(np.uint32) << 16).view(np.float32).reshape(-1, w)
    if n in ("F16", "F32"): return d[r0 * w:r1 * w].astype(np.float32).reshape(-1, w)
    sys.exit(f"length: the full model holds {t.name} as {n}")


R = {t.name: t for t in gguf.GGUFReader(a.ref).tensors}; F = gguf.GGUFReader(a.file).tensors; im = {}
if a.to == "plain":
    G = ctypes.CDLL(a.lib); G.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64] * 3 + [ctypes.c_void_p]; G.ggml_quantize_chunk.restype = ctypes.c_size_t
    t = {x.name: np.array(x.data, dtype=np.float64).reshape(-1) for x in gguf.GGUFReader(a.im).tensors}; im = {n[:-8]: (v / max(t[n[:-8] + ".counts"].max(), 1)).astype(np.float32) for n, v in t.items() if n.endswith(".in_sum2")}
shutil.copyfile(a.file, a.out); O = np.memmap(a.out, np.uint8, "r+"); rep = []; todo = [t for t in F if t.name.startswith(a.match) and t.tensor_type.name in AT and t.name in R and len(R[t.name].shape) == len(t.shape) and int(t.shape[0]) % 256 == 0]
if not todo: sys.exit("length: no tensor to do")


def one(t):
    k = t.tensor_type; w = int(t.shape[0]); rows = int(t.n_elements) // w; raw = np.asarray(t.data).reshape(rows, -1); rs = raw.shape[1]; bs = rs // (w // 256); goal = 1.0; f = R[t.name]
    if a.to == "plain":
        G.ggml_quantize_init(int(k)); pick = np.linspace(0, rows - 1, min(a.rows, rows)).astype(int); x = np.concatenate([full(f, i, i + 1) for i in pick]).copy(); q = np.zeros((len(pick), rs), np.uint8); m = im.get(t.name)
        G.ggml_quantize_chunk(int(k), x.ctypes.data, q.ctypes.data, 0, len(pick), w, m.ctypes.data if m is not None else None); y = gguf.quants.dequantize(q, k).reshape(x.shape); goal = float((x.astype(np.float64) * y).sum() / (x.astype(np.float64) ** 2).sum())
    was = []; now = []; left = 0; step = max(1, (1 << 24) // w)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step); x = full(f, r0, r1); y = gguf.quants.dequantize(raw[r0:r1], k).reshape(x.shape); xx = np.einsum("ij,ij->i", x, x, dtype=np.float64); xy = np.einsum("ij,ij->i", x, y, dtype=np.float64)
        c = np.where(xy > 0, goal * xx / np.maximum(xy, 1e-30), 1.0); bad = (c > 1.25) | (c < 0.8) | (xx == 0); c[bad] = 1.0; left += int(bad.sum()); was.append(xy.sum()); now.append(((xy * c).sum(), xx.sum()))
        b = np.array(raw[r0:r1]).reshape(r1 - r0, w // 256, bs)
        for p in AT[k.name]: d = b[:, :, p:p + 2].copy().view(np.float16); b[:, :, p:p + 2] = (d.astype(np.float32) * c[:, None, None].astype(np.float32)).astype(np.float16).view(np.uint8)
        at = t.data_offset + r0 * rs; O[at:at + (r1 - r0) * rs] = b.reshape(-1)
    xx = sum(v[1] for v in now); return {"name": t.name, "type": k.name, "kept": sum(was) / xx, "goal": goal, "kept_now": sum(v[0] for v in now) / xx, "rows_left": left}


t0 = time.time(); last = t0
if a.to == "plain": [G.ggml_quantize_init(int(k)) for k in {t.tensor_type for t in todo}]
gguf.quants.dequantize(np.asarray(todo[0].data).reshape(-1, np.asarray(todo[0].data).reshape(int(todo[0].n_elements) // int(todo[0].shape[0]), -1).shape[1])[:1], todo[0].tensor_type)
with ThreadPoolExecutor(a.threads) as ex:
    for i, r in enumerate(ex.map(one, todo), 1):
        rep.append(r)
        if time.time() - last > 30: last = time.time(); print(f"length: {i} of {len(todo)} tensors, {last - t0:.0f} s", flush=True)
O.flush()
if a.report: json.dump(rep, open(a.report, "w"), indent=0)
ty = sorted({r["type"] for r in rep}); mean = lambda k, y: np.mean([r[k] for r in rep if r["type"] == y])
print(f"length, to {a.to}: {len(rep)} tensors, {sum(r['rows_left'] for r in rep)} rows left; kept before -> goal: " + ", ".join(f"{y} {mean('kept', y):.3f} -> {mean('goal', y):.3f}" for y in ty) + f"; {time.time() - t0:.0f} s")
