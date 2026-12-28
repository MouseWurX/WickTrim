#!/usr/bin/env python3
"""Better rounding inside a finished GGUF file: the same types, the same bytes and the same speed. Only the codes and scales
inside each block change.

  iq_round.py --gate GATE --ref ref-bf16.gguf --file PLANNED.gguf --hess hess/ --out ROUNDED.gguf [--match RE] [--sweeps 4] [--device cuda]

GATE is plan_gate.py's folder. Nothing is rounded until every part of the model was tested alone at every size and this exact plan has beaten the
rivals' real files (exit 3).

llama-quantize rounds each block on its own, with one importance value per column (the diagonal of H_in). This script
starts from its codes and lowers the layer's real output error, tr(D H_in D^T), where D = the written weight - the full
weight and H_in = E[x x^T] is the whole matrix from hess_hf.py. It makes exact block moves:
  codes:  a group's (4 or 8 columns) best grid entry and signs, with everything else held still
  scales: each sub-block's 4-bit scale, and the block's own scale
A move is taken only if it lowers the (damped) error, so a tensor never ends worse on the text H_in was measured on.

The goal, the layer's reconstruction error, is the one GSQ minimizes (Gumbel-softmax quantization, ISTA DASLab,
arXiv 2604.18556, Apache-2.0). The method is not GSQ's: GSQ learns the codes by gradient through a softmax relaxation.
This is discrete coordinate descent on the types' own grids, and our own code.

Types: IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q2_0 IQ4_NL MXFP4 Q5_0 Q4_K Q5_K Q6_K. Any other type is copied as it is
and listed.

--damp adds a little to H_in's diagonal. The error this script reports is on the words it read, and on new words the gain
is smaller. In our test on one matrix of Qwen3 0.6B, damping of 0.3 gave the lowest error on new text when little text was
read, so it is the default. More text is better. Results on whole models are in docs/studies.md.

Where to start reading: improve() is the whole loop, Mat.codes() and Mat.scales() are the two moves, and unpack()/pack()
translate a type's bytes to codes and back. MatK does the same for the K types, which also have an offset.
"""

import argparse, hashlib, json, os, re, shutil, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

QK = 256
ROWS = 32768  # of one matrix at a time
# group: columns a grid entry covers; sub: columns a 4-bit scale covers; scale = d * (a + b * ls); even: an even number of
# minus signs in every 8 columns (7 sign bits are stored, the eighth follows)
KIND = {
    # signed: the grid holds the values with their signs (2,048 entries, each moved up or down by 1/8), so no sign bits are searched
    "IQ1_M": dict(group=8, sub=16, a=1.0, b=2.0, even=False, signed=True),
    # shared: one +-1/8 shift for all 32 columns of a sub-block (IQ1_M has one for every 8), so a group's pick is held to the
    # sub-block's half of the grid and the shift is chosen with the sub-block's scale
    "IQ1_S": dict(group=8, sub=32, a=1.0, b=2.0, even=False, signed=True, shared=True),
    "IQ2_XXS": dict(group=8, sub=32, a=0.125, b=0.25, even=True),
    "IQ2_XS": dict(group=8, sub=16, a=0.125, b=0.25, even=True),
    "IQ2_S": dict(group=8, sub=16, a=0.125, b=0.25, even=False),
    "IQ3_XXS": dict(group=4, sub=32, a=0.25, b=0.5, even=True),
    "IQ3_S": dict(group=4, sub=32, a=1.0, b=2.0, even=False),
    "IQ4_XS": dict(group=1, sub=32, a=-32.0, b=1.0, even=False),
    # one value a column, one scale a block, no sub-block scales. Their blocks are short (64, 32, 32), so they fit rows the
    # 256-wide I-quants can't (such as Nemotron Cascade's experts, 2688 and 1856 wide)
    "Q2_0": dict(qk=64, group=1, sub=64, a=1.0, b=0.0, even=False, flat=True),
    "IQ4_NL": dict(qk=32, group=1, sub=32, a=1.0, b=0.0, even=False, flat=True),
    "MXFP4": dict(qk=32, group=1, sub=32, a=1.0, b=0.0, even=False, flat=True, pow2=True),
    # line: the levels are evenly spaced (-16 to 15), so the nearest one is the best one and no list of 32 is searched
    "Q5_0": dict(qk=32, group=1, sub=32, a=1.0, b=0.0, even=False, flat=True, line=True),
}
# the K types: value = d * ls * level - dmin * lm, a scale and an offset for every 16 or 32 columns (Q6_K: a signed scale, no offset)
KQ = {
    "Q4_K": dict(levels=16, sub=32, zero=0),
    "Q5_K": dict(levels=32, sub=32, zero=0),
    "Q6_K": dict(levels=64, sub=16, zero=32),
}
for _k in KQ:
    KIND[_k] = dict(group=1, sub=KQ[_k]["sub"], a=0.0, b=1.0, even=False, affine=True)
for _k in KIND.values():
    _k.setdefault("qk", QK)
    _k.setdefault("flat", False)
    _k.setdefault("pow2", False)
    _k.setdefault("line", False)
    _k.setdefault("affine", False)
    _k.setdefault("signed", False)
    _k.setdefault("shared", False)


def grid_of(kind):
    """the type's magnitudes [entries, group] (one-column types: their signed values)"""
    from gguf import quants

    if kind in ("IQ4_XS", "IQ4_NL"):
        return np.array(quants.IQ4_NL.kvalues, dtype=np.float32)[:, None]
    if kind == "Q2_0":
        return np.array([-1, 0, 1, 2], dtype=np.float32)[:, None]
    if kind == "Q5_0":
        return np.arange(-16, 16, dtype=np.float32)[:, None]
    if kind == "MXFP4":
        return np.array(quants.MXFP4.kvalues, dtype=np.float32)[:, None]
    c = getattr(quants, kind)
    c.init_grid()
    if kind in ("IQ1_M", "IQ1_S"):
        g = np.array(c.grid, dtype=np.float32).reshape(c.grid_shape)
        return np.concatenate([g + c.delta, g - c.delta])
    return np.array(c.grid, dtype=np.float32).reshape(c.grid_shape)


def bits(x, n):
    return (x[..., None] >> np.arange(n, dtype=x.dtype)) & 1


def unbits(b, dtype):
    return (b.astype(np.uint32) << np.arange(b.shape[-1], dtype=np.uint32)).sum(-1).astype(dtype)


def signs7(s7):
    """7 stored bits -> 8 minus-sign flags, the eighth making their number even (ggml's ksigns table)"""
    b = bits(s7.astype(np.uint8), 7)
    return np.concatenate([b, b.sum(-1, keepdims=True).astype(np.uint8) & 1], -1)


def unpack(kind, blocks):
    """raw blocks [n, bytes] -> d [n], ls [n, subs], idx [n, 256/group], neg [n, 256] (0/1; zeros for IQ4_XS)"""
    n = len(blocks)
    none = lambda k: (np.zeros((n, 1), np.int64), np.zeros((n, k), np.uint8))
    if kind == "MXFP4":
        from gguf import quants

        d = np.asarray(quants.MXFP4.e8m0_to_fp32_half(blocks[:, 0]), dtype=np.float32)
        q = blocks[:, 1:]
        ls, neg = none(32)
        return d, ls, np.concatenate([q & 15, q >> 4], -1).astype(np.int64), neg
    if kind == "Q5_0":
        d = blocks[:, :2].copy().view(np.float16)[:, 0].astype(np.float32)
        q = blocks[:, 6:]
        ls, neg = none(32)
        return (
            d,
            ls,
            (np.concatenate([q & 15, q >> 4], -1) | (bits(blocks[:, 2:6], 8).reshape(n, 32) << 4)).astype(np.int64),
            neg,
        )
    if kind in ("Q2_0", "IQ4_NL"):
        d = blocks[:, :2].copy().view(np.float16)[:, 0].astype(np.float32)
        q = blocks[:, 2:]
        if kind == "IQ4_NL":
            ls, neg = none(32)
            return d, ls, np.concatenate([q & 15, q >> 4], -1).astype(np.int64), neg
        ls, neg = none(64)
        return d, ls, np.stack([(q >> (2 * k)) & 3 for k in range(4)], -1).reshape(n, 64).astype(np.int64), neg
    u16 = lambda a: a.copy().view(np.uint16)
    u32 = lambda a: a.copy().view(np.uint32)
    nib = lambda a: np.stack([a & 15, a >> 4], -1).reshape(n, -1)
    if kind == "IQ1_M":  # the scale's 16 bits sit in the top 4 of the four 16-bit words that hold the 3-bit sub-block scales
        sc, qh = u16(blocks[:, 48:56]), blocks[:, 32:48]
        d = np.zeros(n, np.uint16)
        for k in range(4):
            d |= (sc[:, k] >> 12) << (4 * k)
        h = nib(qh).astype(np.int64)
        ls = np.stack([(sc >> (3 * k)) & 7 for k in range(4)], -1).reshape(n, 16).astype(np.int64)
        return d.view(np.float16).astype(np.float32), ls, blocks[:, :32].astype(np.int64) | (h << 8), np.zeros((n, QK), np.uint8)
    d = blocks[:, :2].copy().view(np.float16)[:, 0].astype(np.float32)
    r = blocks[:, 2:]
    if kind == "IQ1_S":  # each 16-bit word: four 3-bit index tops, the 3-bit scale, then the shift's sign (set = -1/8)
        qh = u16(r[:, 32:48]).astype(np.int64)
        hi = np.stack([((qh >> (3 * k)) & 7) | ((qh >> 15) << 3) for k in range(4)], -1).reshape(n, 32)
        return d, (qh >> 12) & 7, r[:, :32].astype(np.int64) | (hi << 8), np.zeros((n, QK), np.uint8)
    if kind == "IQ2_XXS":
        q = u32(r).reshape(n, 8, 2)
        idx = q[..., 0].copy().view(np.uint8).reshape(n, 32)
        hi = q[..., 1]
        s = np.stack([(hi >> (7 * k)) & 127 for k in range(4)], -1).reshape(n, 32)
        return d, hi >> 28, idx.astype(np.int64), signs7(s).reshape(n, QK)
    if kind == "IQ3_XXS":
        hi = u32(r[:, 64:96])
        s = np.stack([(hi >> (7 * k)) & 127 for k in range(4)], -1).reshape(n, 32)
        return d, hi >> 28, r[:, :64].astype(np.int64), signs7(s).reshape(n, QK)
    if kind == "IQ2_XS":
        q = u16(r[:, :64])
        return d, nib(r[:, 64:72]), (q & 511).astype(np.int64), signs7(q >> 9).reshape(n, QK)
    if kind == "IQ2_S":
        qh = r[:, 64:72]
        hi = np.stack([(qh >> (2 * k)) & 3 for k in range(4)], -1).reshape(n, 32).astype(np.int64)
        return d, nib(r[:, 72:80]), r[:, :32].astype(np.int64) | (hi << 8), bits(r[:, 32:64], 8).reshape(n, QK)
    if kind == "IQ3_S":
        hi = bits(r[:, 64:72], 8).reshape(n, 64).astype(np.int64)
        return d, nib(r[:, 104:108]), r[:, :64].astype(np.int64) | (hi << 8), bits(r[:, 72:104], 8).reshape(n, QK)
    if kind == "IQ4_XS":
        h = u16(r[:, :2])[:, 0]
        hi = np.stack([(h >> (2 * k)) & 3 for k in range(8)], -1)
        lo = nib(r[:, 2:6])
        q = r[:, 6:].reshape(n, 8, 16)
        idx = np.concatenate([q & 15, q >> 4], -1).reshape(n, QK)
        return d, (lo | (hi << 4)).astype(np.int64), idx.astype(np.int64), np.zeros((n, QK), np.uint8)
    raise ValueError(kind)


def pack(kind, d, ls, idx, neg):
    n = len(d)
    if KIND[kind]["flat"]:
        q = idx.astype(np.uint8)
        if kind == "Q5_0":
            return np.concatenate(
                [
                    d.astype(np.float16).reshape(n, 1).view(np.uint8),
                    unbits((q >> 4).reshape(n, 4, 8), np.uint8),
                    (q[:, :16] & 15) | ((q[:, 16:] & 15) << 4),
                ],
                1,
            )
        if kind == "Q2_0":
            q = q.reshape(n, 16, 4)
            q = q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)
        else:
            q = q[:, :16] | (q[:, 16:] << 4)
        if kind != "MXFP4":
            return np.concatenate([d.astype(np.float16).reshape(n, 1).view(np.uint8), q], 1)
        # d = 2^(e - 128), a zero block keeps the smallest scale
        e = np.clip(np.round(np.log2(np.maximum(d.astype(np.float64), 2.0**-126))) + 128, 0, 254).astype(np.uint8)
        return np.concatenate([e.reshape(n, 1), q], 1)
    D = d.astype(np.float16).reshape(n, 1).view(np.uint8)
    ls = ls.astype(np.uint32)
    idx = idx.astype(np.uint32)
    b = lambda a: np.ascontiguousarray(a).view(np.uint8).reshape(n, -1)
    nib = lambda a: (a[:, 0::2] | (a[:, 1::2] << 4)).astype(np.uint8)
    if kind == "IQ1_M":
        f = d.astype(np.float16).view(np.uint16).astype(np.uint32)
        sc = (ls.reshape(n, 4, 4) << (3 * np.arange(4, dtype=np.uint32))).sum(-1).astype(np.uint32)
        sc |= ((f[:, None] >> (4 * np.arange(4, dtype=np.uint32))) & 15) << 12
        return np.concatenate([(idx & 255).astype(np.uint8), nib(idx >> 8), b(sc.astype(np.uint16))], 1)
    if kind == "IQ1_S":
        g = idx.reshape(n, 8, 4)
        sh = g >> 11
        if (sh != sh[..., :1]).any():
            raise ValueError("IQ1_S: the groups of a sub-block have different shifts")
        qh = ((g >> 8) & 7) << (3 * np.arange(4, dtype=np.uint32))
        qh = qh.sum(-1) | (ls << 12) | (sh[..., 0] << 15)
        return np.concatenate([D, (idx & 255).astype(np.uint8), b(qh.astype(np.uint16))], 1)
    if KIND[kind]["even"]:
        g = neg.reshape(n, 32, 8)
        if (g.sum(-1) & 1).any():
            raise ValueError(f"{kind}: odd number of minus signs in a group of 8")
        s = unbits(g[..., :7], np.uint32)
    if kind in ("IQ2_XXS", "IQ3_XXS"):
        s4 = s.reshape(n, 8, 4)
        hi = (s4[..., 0] | (s4[..., 1] << 7) | (s4[..., 2] << 14) | (s4[..., 3] << 21) | (ls << 28)).astype(np.uint32)
        if kind == "IQ3_XXS":
            return np.concatenate([D, idx.astype(np.uint8), b(hi)], 1)
        lo = idx.astype(np.uint8).reshape(n, 8, 4).copy().view(np.uint32)[..., 0]
        return np.concatenate([D, b(np.stack([lo, hi], -1))], 1)
    if kind == "IQ2_XS":
        return np.concatenate([D, b((idx | (s << 9)).astype(np.uint16)), nib(ls)], 1)
    sg = unbits(neg.reshape(n, 32, 8), np.uint8)
    if kind == "IQ2_S":
        h = (idx >> 8).reshape(n, 8, 4)
        qh = (h << (2 * np.arange(4, dtype=np.uint32))).sum(-1).astype(np.uint8)
        return np.concatenate([D, (idx & 255).astype(np.uint8), sg, qh, nib(ls)], 1)
    if kind == "IQ3_S":
        return np.concatenate(
            [D, (idx & 255).astype(np.uint8), unbits((idx >> 8).reshape(n, 8, 8), np.uint8), sg, nib(ls)], 1
        )
    if kind == "IQ4_XS":
        h = ((ls >> 4) << (2 * np.arange(8, dtype=np.uint32))).sum(-1).astype(np.uint16)
        q = idx.reshape(n, 8, 32)
        return np.concatenate([D, b(h), nib(ls & 15), b((q[..., :16] | (q[..., 16:] << 4)).astype(np.uint8))], 1)
    raise ValueError(kind)


def unpack_k(kind, blocks):
    """raw blocks -> d [n], dmin [n], ls [n, subs], lm [n, subs], level [n, 256]"""
    n = len(blocks)
    f16 = lambda a: a.copy().view(np.float16)[:, 0].astype(np.float32)
    if kind == "Q6_K":
        ql = blocks[:, :128].reshape(n, 2, 64)
        qh = blocks[:, 128:192].reshape(n, 2, 32)
        lo = np.concatenate([ql & 15, ql >> 4], -1)
        hi = np.concatenate([(qh >> (2 * k)) & 3 for k in range(4)], -1)
        ls = blocks[:, 192:208].copy().view(np.int8).astype(np.int64)
        return (
            f16(blocks[:, 208:210]),
            np.zeros(n, np.float32),
            ls,
            np.zeros_like(ls),
            (lo | (hi << 4)).reshape(n, QK).astype(np.int64),
        )
    a, b, c = (blocks[:, 4 + 4 * k : 8 + 4 * k] for k in range(3))
    ls = np.concatenate([a & 63, (c & 15) | ((a >> 2) & 48)], -1).astype(np.int64)
    lm = np.concatenate([b & 63, (c >> 4) | ((b >> 2) & 48)], -1).astype(np.int64)
    q = blocks[:, -128:].reshape(n, 4, 32)
    idx = np.concatenate([q & 15, q >> 4], -1)
    if kind == "Q5_K":
        idx = idx | (bits(blocks[:, 16:48], 8).transpose(0, 2, 1).reshape(n, 4, 64) << 4)
    return f16(blocks[:, :2]), f16(blocks[:, 2:4]), ls, lm, idx.reshape(n, QK).astype(np.int64)


def pack_k(kind, d, dmin, ls, lm, idx):
    n = len(d)
    half = lambda x: x.astype(np.float16).reshape(n, 1).view(np.uint8)
    q = idx.astype(np.uint8)
    if kind == "Q6_K":
        g = q.reshape(n, 2, 128)
        lo, hi = g & 15, g >> 4
        h = hi.reshape(n, 2, 4, 32)
        ql = lo[..., :64] | (lo[..., 64:] << 4)
        qh = h[:, :, 0] | (h[:, :, 1] << 2) | (h[:, :, 2] << 4) | (h[:, :, 3] << 6)
        return np.concatenate([ql.reshape(n, 128), qh.reshape(n, 64), ls.astype(np.int8).view(np.uint8), half(d)], 1)
    ls, lm = ls.astype(np.uint8), lm.astype(np.uint8)
    g = q.reshape(n, 4, 64)
    lo = g & 15
    sc = np.concatenate(
        [
            (ls[:, :4] & 63) | ((ls[:, 4:] >> 4) << 6),
            (lm[:, :4] & 63) | ((lm[:, 4:] >> 4) << 6),
            (ls[:, 4:] & 15) | ((lm[:, 4:] & 15) << 4),
        ],
        1,
    )
    out = [half(d), half(dmin), sc]
    if kind == "Q5_K":
        out.append(unbits((q >> 4).reshape(n, 8, 32).transpose(0, 2, 1), np.uint8))
    return np.concatenate(out + [(lo[..., :32] | (lo[..., 32:] << 4)).reshape(n, 128)], 1)


class Mat:
    """one or more matrices [B, N, K] of a type, their codes and the error state R = (Q - W) H on the device"""

    def __init__(self, kind, raw, W, H, dev, damp):
        self.kind, self.c, self.shape = kind, KIND[kind], W.shape
        B, N, K = W.shape
        self.qk = self.c["qk"]
        self.nb = K // self.qk
        d, ls, idx, neg = unpack(kind, raw)
        t = lambda a, ty: torch.from_numpy(np.ascontiguousarray(a).astype(ty)).to(dev)
        self.d = t(d, np.float32).view(B, N, self.nb)
        self.ls = t(ls, np.int64).view(B, N, -1)
        self.idx = t(idx, np.int64).view(B, N, -1)
        self.sg = 1 - 2 * t(neg, np.float32).view(B, N, K)
        self.grid = torch.from_numpy(grid_of(kind)).to(dev)
        self.W = W.to(dev).float()
        H = H.to(dev).float()
        m = H.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-20)
        self.H = H / m[:, None, None]
        self.H.diagonal(dim1=-2, dim2=-1).add_(damp)
        self.unit = self.grid[self.idx].reshape(B, N, K) * self.sg  # the values before scaling
        self.Q = self.unit * self.scale()
        self.resync()

    def scale(self):
        c = self.c
        s = self.d.repeat_interleave(self.qk // c["sub"], -1) * (c["a"] + c["b"] * self.ls)
        return s.repeat_interleave(c["sub"], -1)

    def restart(self):
        """For types with one value a column: llama.cpp takes the block's largest weight as the scale (Q2_0 then never uses its +2
        level and rounds most weights to 0). This looks for a better start: the scale and sign with the least error on H's diagonal.
        """
        B, N, K = self.shape
        q = self.qk
        G = self.W.view(B, N, -1, q)
        hd = self.H.diagonal(dim1=-2, dim2=-1).view(B, 1, -1, q)
        v = self.grid[:, 0]
        top = G.abs().amax(-1).clamp_min(1e-12)
        best = (((self.Q.view_as(G) - G) ** 2) * hd).sum(-1)
        if self.c["pow2"]:
            e = torch.round(torch.log2(top / v.abs().max()))
            cand = [torch.exp2(e + j) for j in (-2, -1, 0, 1)]
        else:
            cand = [sg * f * top / v.abs().max() for sg in (1.0, -1.0) for f in torch.linspace(0.3, 1.1, 17).tolist()]
        for s in cand:
            if not self.c["pow2"]:
                s = s.half().float()
            if self.c["line"]:
                k = (
                    torch.round(G / torch.where(s == 0, torch.ones_like(s), s)[..., None]).clamp(v[0], v[-1]) - v[0]
                ).long()
            else:
                k = ((s[..., None, None] * v - G[..., None]) ** 2).argmin(-1)
            err = (((v[k] * s[..., None] - G) ** 2) * hd).sum(-1)
            m = err < best
            best = torch.where(m, err, best)
            self.d = torch.where(m, s, self.d)
            self.idx = torch.where(m[..., None], k, self.idx.view(B, N, -1, q)).view(B, N, K)
        self.unit = v[self.idx]
        self.Q = self.unit * self.scale()
        self.resync()

    def resync(self):
        self.R = (self.Q - self.W) @ self.H

    def loss(self):
        return ((self.Q - self.W) * self.R).sum((-2, -1))

    def put(self, a, b, new, take):
        """columns a:b become new where take [B, N]"""
        dl = torch.where(take[..., None], new - self.Q[..., a:b], torch.zeros((), device=new.device))
        s, e = self.win
        self.Q[..., a:b] += dl
        self.R[..., s:e] += dl @ self.H[:, a:b, s:e]

    def windows(self, step):
        """The starts of steps of `step` columns, 256 columns at a time. Inside a window, put() keeps only the window's own columns of
        R right, and the rest get the window's whole change in one go at its end. The sums are the same as updating all of R at
        every step, with far less memory traffic.
        """
        K = self.shape[-1]
        w = max(256, step)
        for s in range(0, K, w):
            e = min(s + w, K)
            self.win = (s, e)
            q0 = self.Q[..., s:e].clone()
            yield from range(s, e, step)
            dq = self.Q[..., s:e] - q0
            if s:
                self.R[..., :s] += dq @ self.H[:, s:e, :s]
            if e < K:
                self.R[..., e:] += dq @ self.H[:, s:e, e:]

    def codes(self, short=32):
        c = self.c
        G = c["group"]
        B, N, K = self.shape
        grid = self.grid
        S = self.scale()
        for a in self.windows(G):
            g, b = a // G, a + G
            Hg = self.H[:, a:b, a:b]
            q = self.Q[..., a:b]
            r = self.R[..., a:b]
            s = S[..., a : a + 1]
            if self.c["line"]:
                lo = grid[0, 0]
                k = torch.round((q - r / Hg[:, :1]) / torch.where(s == 0, torch.ones_like(s), s)).clamp(lo, grid[-1, 0])
                x = s * k
                dl = x - q
                k = (k - lo).long()[..., 0]
                take = (dl * dl * Hg[:, :1] + 2 * dl * r < -1e-9)[..., 0] & (k != self.idx[..., a])
                self.put(a, b, x, take)
                self.idx[..., a] = torch.where(take, k, self.idx[..., a])
                continue
            if G == 1:
                x = s * grid[:, 0]
                dl = x - q
                cost = dl * dl * Hg + 2 * dl * r
                m, k = cost.min(-1)
                take = (m < -1e-9) & (k != self.idx[..., a])
                self.put(a, b, x.gather(-1, k[..., None]), take)
                self.idx[..., a] = torch.where(take, k, self.idx[..., a])
                continue
            t = (
                q - torch.linalg.solve(Hg.double(), r.double().transpose(-1, -2)).transpose(-1, -2).float()
            )  # the free optimum
            sg = torch.ones_like(t) if c["signed"] else torch.where((t < 0) ^ (s < 0), -1.0, 1.0)
            if c[
                "even"
            ]:  # keep this group's own parity, so each 8 columns stay even: flip the cheapest sign if it's off
                off = sg.prod(-1) != self.sg[..., a:b].prod(-1)
                w = (t.abs() * Hg.diagonal(dim1=-2, dim2=-1)[:, None].sqrt()).argmin(-1, keepdim=True)
                sg = torch.where(off[..., None], sg.scatter(-1, w, -sg.gather(-1, w)), sg)
            # the diagonal picks a short list of grid entries, the full small block decides among them
            hd = Hg.diagonal(dim1=-2, dim2=-1)[:, None]
            tt = t * sg
            cd = -2 * s * ((tt * hd) @ grid.T) + s * s * (hd @ (grid**2).T)
            if c["shared"]:  # only the half of the grid with the sub-block's shift
                half = (torch.arange(len(grid), device=cd.device) >> 11)[None, None]
                cd = torch.where(half != (self.idx[..., g] >> 11)[..., None], torch.full_like(cd, float("inf")), cd)
            k = cd.topk(min(short, len(grid)), largest=False).indices  # [B, N, short]
            x = grid[k] * (sg * s)[:, :, None]
            dl = x - q[:, :, None]
            cost = ((dl @ Hg[:, None]) * dl).sum(-1) + 2 * (dl * r[:, :, None]).sum(-1)
            m, j = cost.min(-1)
            take = m < -1e-9
            pick = lambda v: v.gather(2, j[..., None, None].expand(-1, -1, 1, G))[:, :, 0]
            self.put(a, b, pick(x), take)
            kk = k.gather(-1, j[..., None])[..., 0]
            self.idx[..., g] = torch.where(take, kk, self.idx[..., g])
            self.sg[..., a:b] = torch.where(take[..., None], sg, self.sg[..., a:b])
            self.unit[..., a:b] = grid[self.idx[..., g]] * self.sg[..., a:b]
        if G == 1:
            self.unit = grid[self.idx][..., 0]

    def scales(self):
        c = self.c
        K = self.shape[-1]
        QK = self.qk
        per = QK // c["sub"]
        lv = c["a"] + c["b"] * torch.arange({"IQ4_XS": 64, "IQ1_M": 8, "IQ1_S": 8}.get(self.kind, 16), device=self.Q.device)
        for a in () if c["flat"] else self.windows(c["sub"]):
            i, b = a // c["sub"], a + c["sub"]
            if c["shared"]:
                self.shift(a, b, i, per, lv)
                continue
            u = self.unit[..., a:b]
            d = self.d[..., i // per]
            uu = ((u @ self.H[:, a:b, a:b]) * u).sum(-1)
            ur = (u * self.R[..., a:b]).sum(-1)
            ds = d[..., None] * (lv - lv[self.ls[..., i]][..., None])
            m, k = (ds * ds * uu[..., None] + 2 * ds * ur[..., None]).min(-1)
            take = m < -1e-9
            self.put(a, b, u * (d * lv[k])[..., None], take)
            self.ls[..., i] = torch.where(take, k, self.ls[..., i])
        for a in self.windows(QK):  # the block's own scale, at the f16 value (MXFP4: the power of two) it is stored as
            i, b = a // QK, a + QK
            q = self.Q[..., a:b]
            qq = ((q @ self.H[:, a:b, a:b]) * q).sum(-1)
            qr = (q * self.R[..., a:b]).sum(-1)
            d = self.d[..., i]
            nd = d * (1 - qr / qq.clamp_min(1e-30))
            nd = torch.exp2(torch.round(torch.log2(nd.clamp_min(1e-30)))) if c["pow2"] else nd.half().float()
            f = torch.where(d != 0, nd / d, torch.ones_like(d)) - 1
            take = (f * f * qq + 2 * f * qr < -1e-9) & torch.isfinite(nd) & (nd != 0)
            self.put(a, b, q * (1 + f)[..., None], take)
            self.d[..., i] = torch.where(take, nd, d)
        self.Q = self.unit * self.scale()
        self.resync()  # drop the drift of many small float32 updates

    def shift(self, a, b, i, per, lv):
        """IQ1_S: the sub-block's scale and its shared shift, chosen together (the shift moves the grid half of its groups)"""
        G = self.c["group"]
        g = slice(a // G, b // G)
        q, r, Hs = self.Q[..., a:b], self.R[..., a:b], self.H[:, a:b, a:b]
        d = self.d[..., i // per]
        qq = ((q @ Hs) * q).sum(-1)
        qr = (q * r).sum(-1)
        best = torch.zeros_like(qq)
        pick = torch.full_like(self.ls[..., i], -1)
        flip = torch.zeros_like(pick, dtype=torch.bool)
        for f in (False, True):
            ix = self.idx[..., g] ^ 2048 if f else self.idx[..., g]
            u = self.grid[ix].reshape(q.shape)
            uu = ((u @ Hs) * u).sum(-1)
            uq = ((u @ Hs) * q).sum(-1)
            ur = (u * r).sum(-1)
            s = d[..., None] * lv
            # dl = s u - q: dl H dl + 2 dl r, with no change costing 0
            cost = s * s * uu[..., None] - 2 * s * uq[..., None] + 2 * s * ur[..., None] + (qq - 2 * qr)[..., None]
            m, k = cost.min(-1)
            take = m < best - 1e-9
            best = torch.where(take, m, best)
            pick = torch.where(take, k, pick)
            flip = torch.where(take, f, flip)
        take = pick >= 0
        ix = torch.where(flip[..., None], self.idx[..., g] ^ 2048, self.idx[..., g])
        u = self.grid[ix].reshape(q.shape)
        self.put(a, b, u * (d * lv[pick.clamp_min(0)])[..., None], take)
        self.ls[..., i] = torch.where(take, pick, self.ls[..., i])
        self.idx[..., g] = torch.where(take[..., None], ix, self.idx[..., g])
        self.unit[..., a:b] = torch.where(take[..., None], u, self.unit[..., a:b])

    def raw(self):
        QK = self.qk
        f = lambda t, w: t.reshape(-1, w).cpu().numpy()
        return pack(
            self.kind,
            self.d.reshape(-1).cpu().numpy(),
            f(self.ls, QK // self.c["sub"]),
            f(self.idx, QK // self.c["group"]),
            f((self.sg < 0).to(torch.uint8), QK),
        )


class MatK(Mat):
    """the K types: every value is s * level - m, with s = d * ls and m = dmin * lm for its 16 or 32 columns"""

    def __init__(self, kind, raw, W, H, dev, damp):
        self.kind, self.c, self.shape = kind, KIND[kind], W.shape
        B, N, K = W.shape
        self.qk = QK
        self.nb = K // QK
        self.k = KQ[kind]
        t = lambda a, ty: torch.from_numpy(np.ascontiguousarray(a).astype(ty)).to(dev)
        d, dm, ls, lm, idx = unpack_k(kind, raw)
        self.d, self.dm = (t(x, np.float32).view(B, N, self.nb) for x in (d, dm))
        self.ls, self.lm = (t(x, np.float32).view(B, N, -1) for x in (ls, lm))
        self.unit = t(idx, np.float32).view(B, N, K) - self.k["zero"]
        self.W = W.to(dev).float()
        H = H.to(dev).float()
        m = H.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-20)
        self.H = H / m[:, None, None]
        self.H.diagonal(dim1=-2, dim2=-1).add_(damp)
        self.Q = self.value()
        self.resync()

    def parts(self):
        """per column: (scale before d, offset before dmin)"""
        s = self.c["sub"]
        return self.ls.repeat_interleave(s, -1) * self.unit, self.lm.repeat_interleave(s, -1)

    def value(self):
        a, b = self.parts()
        return self.d.repeat_interleave(QK, -1) * a - self.dm.repeat_interleave(QK, -1) * b

    def codes(self, short=0):
        z, top = -self.k["zero"], self.k["levels"] - 1 - self.k["zero"]
        sub = self.c["sub"]
        per = QK // sub
        s, m = self.d.repeat_interleave(per, -1) * self.ls, self.dm.repeat_interleave(per, -1) * self.lm
        for a in self.windows(1):
            # one column has one best real value, and the levels are evenly spaced: the nearest one is the best one
            h = self.H[:, a, a][:, None]
            q = self.Q[..., a]
            r = self.R[..., a]
            sa, ma = s[..., a // sub], m[..., a // sub]
            k = torch.round((q - r / h + ma) / torch.where(sa == 0, torch.ones_like(sa), sa)).clamp(z, top)
            x = sa * k - ma
            dl = x - q
            take = (dl * dl * h + 2 * dl * r < -1e-9) & (sa != 0) & (k != self.unit[..., a])
            self.put(a, a + 1, x[..., None], take)
            self.unit[..., a] = torch.where(take, k, self.unit[..., a])

    def scales(self):
        sub = self.c["sub"]
        per = QK // sub
        six = self.kind == "Q6_K"
        # Q6_K's scale has 256 steps: the 33 around the one it has are tried (each sweep can move on from there)
        lv = (
            torch.arange(-16, 17, device=self.Q.device).float()
            if six
            else torch.arange(64, device=self.Q.device).float()
        )
        for a in self.windows(sub):
            # every scale the block can store, each with the offset that suits it best
            i, b = a // sub, a + sub
            u = self.unit[..., a:b]
            H = self.H[:, a:b, a:b]
            R = self.R[..., a:b]
            d, dm = self.d[..., i // per], self.dm[..., i // per]
            uH = u @ H
            uu, ur = (uH * u).sum(-1), (u * R).sum(-1)
            L = (self.ls[..., i, None] + lv).clamp(-128, 127) if six else lv.expand(*d.shape, -1)
            ds = d[..., None] * (L - self.ls[..., i, None])
            lm = self.lm[..., i, None].expand_as(ds)
            do = torch.zeros_like(ds)
            if not six:
                uo, oo, ro = uH.sum(-1), H.sum((-2, -1))[:, None].clamp_min(1e-30), R.sum(-1)
                safe = torch.where(dm == 0, torch.ones_like(dm), dm)[..., None]
                lm = torch.where(
                    dm[..., None] == 0,
                    lm,
                    torch.round(lm + (ds * uo[..., None] + ro[..., None]) / oo[..., None] / safe).clamp(0, 63),
                )
                do = dm[..., None] * (lm - self.lm[..., i, None])
            cost = ds * ds * uu[..., None] + 2 * ds * ur[..., None]
            if not six:
                cost = cost + do * do * oo[..., None] - 2 * ds * do * uo[..., None] - 2 * do * ro[..., None]
            m, k = cost.min(-1)
            take = m < -1e-9
            nl, no = L.gather(-1, k[..., None])[..., 0], lm.gather(-1, k[..., None])[..., 0]
            self.put(a, b, (d * nl)[..., None] * u - (dm * no)[..., None], take)
            self.ls[..., i] = torch.where(take, nl, self.ls[..., i])
            self.lm[..., i] = torch.where(take, no, self.lm[..., i])
        A, O = self.parts()
        for a in self.windows(QK):  # the block's own scale and offset together, at the f16 values they are stored as
            i, b = a // QK, a + QK
            x, o = A[..., a:b], O[..., a:b]
            H = self.H[:, a:b, a:b]
            R = self.R[..., a:b]
            d, dm = self.d[..., i], self.dm[..., i]
            xH = x @ H
            xx, xr = (xH * x).sum(-1), (x * R).sum(-1)
            xo, oo, ro = (xH * o).sum(-1), ((o @ H) * o).sum(-1), (o * R).sum(-1)
            det = xx * oo - xo * xo
            both = det > 1e-6 * xx * oo
            safe = torch.where(both, det, torch.ones_like(det))
            gd = torch.where(both, (-xr * oo + ro * xo) / safe, -xr / xx.clamp_min(1e-30))
            go = torch.where(both, (ro * xx - xr * xo) / safe, torch.zeros_like(det))
            nd, no = (d + gd).half().float(), (dm + go).half().float()
            e, g = nd - d, no - dm
            take = (
                (e * e * xx + g * g * oo - 2 * e * g * xo + 2 * e * xr - 2 * g * ro < -1e-9)
                & torch.isfinite(nd)
                & torch.isfinite(no)
                & (no >= 0)
                & (nd != 0)
            )
            self.put(a, b, nd[..., None] * x - no[..., None] * o, take)
            self.d[..., i] = torch.where(take, nd, d)
            self.dm[..., i] = torch.where(take, no, dm)
        self.Q = self.value()
        self.resync()

    def raw(self):
        f = lambda t, w: t.reshape(-1, w).cpu().numpy()
        n = QK // self.c["sub"]
        return pack_k(
            self.kind,
            self.d.reshape(-1).cpu().numpy(),
            self.dm.reshape(-1).cpu().numpy(),
            f(self.ls, n).astype(np.int64),
            f(self.lm, n).astype(np.int64),
            f(self.unit + self.k["zero"], QK),
        )


def improve(kind, raw, W, H, dev="cpu", sweeps=4, damp=0.3, tol=0.002):
    """raw blocks of matrices W [B, N, K] with input Hessians H [B, K, K] -> (new raw blocks, loss before [B], after [B])"""
    m = (MatK if KIND[kind]["affine"] else Mat)(kind, raw, W, H, dev, damp)
    first = last = m.loss()
    keep = raw
    if KIND[kind]["flat"]:
        m.restart()
        last = m.loss().clamp_min(first)  # the start is chosen on the diagonal; the sweeps must still win
    for _ in range(sweeps):
        m.scales()
        m.codes()
        m.scales()
        now = m.loss()
        if float(now.sum()) >= float(last.sum()):
            break
        done = float(last.sum() - now.sum()) < tol * float(first.sum())
        last = now
        keep = m.raw()
        if done:
            break
    # a matrix that ended no better keeps the file's own blocks
    bad = (last >= first).cpu().numpy()
    if bad.any() and keep is not raw:
        keep = keep.reshape(len(W), -1, raw.shape[-1]).copy()
        keep[bad] = raw.reshape(keep.shape)[bad]
        keep = keep.reshape(raw.shape)
    return keep, first.cpu(), torch.minimum(first, last).cpu()


_read = {}  # the last two tensors' sums: gate and up read the same inputs, so theirs are read from disk once


def hessians(a, name, W):
    """-> (f, rows): f(es) gives the input statistics of matrices es, on the device. The sums stay in the 16 bits they are stored
    in, and only one batch at a time is opened up.
    """
    key = re.sub(r"ffn_(gate|up)_", "ffn_gate_up_", name)
    if key not in _read:
        while len(_read) > 1:
            del _read[next(iter(_read))]
        h = torch.load(os.path.join(a.hess, name + ".pt"), map_location="cpu")
        Hi = h["H_in"].to(a.device)
        pool = None
        n = torch.as_tensor(h["n"], dtype=torch.float32).reshape(-1)
        if Hi.dim() == 3:
            # an expert seen on few words has a poor picture of its own inputs, and an exact search would fit the noise: lean on
            # the average of all experts, evenly at as many words as the matrix has columns, less as it saw more
            share = (n / n.sum().clamp(min=1)).to(a.device)
            pool = torch.zeros(Hi.shape[1:], device=a.device)
            for i in range(0, len(n), 32):
                pool += torch.einsum("e,eij->ij", share[i : i + 32], Hi[i : i + 32].float())
        _read[key] = (Hi, n, pool)
    Hi, n, pool = _read[key]
    if pool is None:
        return (lambda es: Hi.float()[None]), n.tolist()
    w = (n / (n + Hi.shape[-1])).to(a.device)
    return (lambda es: torch.lerp(pool[None], Hi[es].float(), w[es][:, None, None])), n.tolist()


def begun(a, tmp, notes):
    """Start the output, or go on with one that was stopped. -> the notes on the tensors that are finished in it.

    The first line of the notes says what the run was started with. If any of it is different now, the work starts again.
    """
    stamp = lambda p: [os.path.getsize(p), os.path.getmtime(p)]
    same = {"ref": stamp(a.ref), "file": stamp(a.file), "hess": [os.path.abspath(a.hess), os.path.getmtime(a.hess)], "sweeps": a.sweeps, "damp": a.damp, "batch": a.batch, "min_rows": a.min_rows, "match": a.match}
    if os.path.exists(tmp) and os.path.exists(notes) and os.path.getsize(tmp) == os.path.getsize(a.file):
        rows = []
        for line in open(notes):
            try:
                rows.append(json.loads(line))
            except ValueError:
                break  # cut off while it was written: that tensor is done again
        if rows and rows[0] == same:
            print(f"iq_round: going on after {len(rows) - 1} finished tensors", flush=True)
            open(notes, "w").write("".join(json.dumps(r) + "\n" for r in rows))
            return rows[1:]
    shutil.copyfile(a.file, tmp)
    open(notes, "w").write(json.dumps(same) + "\n")
    return []


def sha(*what):
    h = hashlib.sha256()
    for x in what:
        if isinstance(x, str) and os.path.isfile(x):
            with open(x, "rb") as f:
                while b := f.read(1 << 24):
                    h.update(b)
        else:
            h.update(x if isinstance(x, bytes) else str(x).encode())
    return h.hexdigest()


def share_of(sizes, k, n):
    """the k-th of n shares, from 1, of {name: size}: the big ones first, each to the share that has the least"""
    load, mine = [0] * n, set()
    for name in sorted(sizes, key=lambda x: (-sizes[x], x)):
        i = load.index(min(load))
        load[i] += sizes[name]
        if i == k - 1:
            mine.add(name)
    return mine


def work(ne):
    """about how long a matrix takes, from its sizes [columns, rows, experts]: one step a column, and long columns make a step slower. On Dory2, sharing by size
    left cards waiting for the one that had the wide matrices"""
    return ne[0] * (1 + (ne[1] if len(ne) > 1 else 1) / 8192) * (ne[2] if len(ne) > 2 else 1)


def piece(folder, name, kind):
    return os.path.join(folder, f"{name.replace('/', '_')}.{kind}")


def put(folder, name, kind, raw, note, hangs_on):
    """leave a rounded weight in the folder. The note comes last: without it the weight does not count"""
    p = piece(folder, name, kind)
    with open(p + ".raw", "wb") as o:
        o.write(raw)
        o.flush()
        os.fsync(o.fileno())
    with open(p + ".part", "w", encoding="utf-8") as o:
        json.dump({**note, "from": hangs_on, "sha": sha(raw)}, o)
    os.replace(p + ".part", p + ".json")


def kept(folder, name, kind, hangs_on, size):
    """a weight that a share has rounded, if it was made from just this -> (its bytes, its note), or None"""
    p = piece(folder, name, kind)
    if not os.path.isfile(p + ".json"):
        return None
    with open(p + ".json", encoding="utf-8") as f:
        note = json.load(f)
    if note.pop("from") != hangs_on or not os.path.isfile(p + ".raw") or os.path.getsize(p + ".raw") != size:
        return None
    with open(p + ".raw", "rb") as f:
        raw = f.read()
    return (raw, note) if note.pop("sha") == sha(raw) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", help="K/N: round the K-th of N shares, on this card or computer, and leave the weights in OUT.shares. Then the same command without "
                    "--share puts them in the file. A weight that no share has made it rounds itself")
    for k in ("gate", "ref", "file", "hess", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--keep", default="", metavar="DIR", help="leave every rounded weight here too. Another file that holds it at the same type, made from the same model "
                    "and numbers, takes it from here")
    ap.add_argument("--match", default=r"^blk\.")
    ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--damp", type=float, default=0.3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=8, help="experts at a time")
    ap.add_argument("--min-rows", type=int, default=128)
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    import gguf
    from gguf.quants import dequantize

    if os.path.abspath(a.file) == os.path.abspath(a.out):
        sys.exit("iq_round: --out must be a new file")
    import plan_gate

    types = plan_gate.file_types(a.file)
    lay = [plan_gate.NAME.match(n) for n in types if re.search(a.match, n)]
    plan_gate.allow(a.gate, a.ref, types, {int(m[1]) for m in lay} if all(lay) else None)
    ref = {t.name: t for t in gguf.GGUFReader(a.ref).tensors}
    tmp, notes, shares = a.out + ".part", a.out + ".part.jsonl", a.keep or a.out + ".shares"
    if a.keep:
        os.makedirs(shares, exist_ok=True)
    mine = None
    if a.share:
        k, n = (int(x) for x in a.share.split("/"))
        if not 1 <= k <= n:
            sys.exit("iq_round: --share wants K/N, the first is 1/N")
        os.makedirs(shares, exist_ok=True)
        mine = share_of({t.name: work([int(x) for x in t.shape]) for t in gguf.GGUFReader(a.file).tensors if re.search(a.match, t.name) and t.tensor_type.name in KIND and t.name in ref
                         and os.path.exists(os.path.join(a.hess, t.name + ".pt"))}, k, n)
    rows = [] if a.share else begun(a, tmp, notes)
    done = {r["name"] for r in rows}
    skipped, few = [], sum(r.pop("few") for r in rows)
    with torch.no_grad(), open(os.devnull if a.share else tmp, "r+b") as f, open(os.devnull if a.share else notes, "a") as note:
        for t in gguf.GGUFReader(a.file).tensors:
            if not re.search(a.match, t.name):
                continue
            kind = t.tensor_type.name
            ne = [int(x) for x in t.shape]
            while len(ne) > 2 and ne[-1] == 1:
                ne.pop()  # newer llama-quantize writes four sizes for every tensor
            if kind not in KIND or t.name not in ref or not os.path.exists(os.path.join(a.hess, t.name + ".pt")):
                if len([x for x in ne if x > 1]) > 1:
                    skipped.append(f"{t.name}:{kind}")
                continue
            if t.name in done or a.share and t.name not in mine:
                continue
            t0 = time.time()
            r = ref[t.name]
            if os.path.isdir(shares):
                hangs_on = sha(np.asarray(r.data).tobytes(), np.asarray(t.data).tobytes(), os.path.join(a.hess, t.name + ".pt"), [kind, ne, a.sweeps, a.damp, a.batch, a.min_rows], __file__)
                if got := kept(shares, t.name, kind, hangs_on, np.asarray(t.data).nbytes):
                    if not a.share:
                        f.seek(int(t.data_offset))
                        f.write(got[0])
                        f.flush()
                        os.fsync(f.fileno())
                        note.write(json.dumps(got[1]) + "\n")
                        note.flush()
                    few += got[1].pop("few")
                    rows.append(got[1])
                    print(f"iq_round: {t.name} {kind} is there from {'an earlier run' if a.keep else 'a share'}", flush=True)
                    continue
            W = torch.from_numpy(np.array(dequantize(r.data, r.tensor_type), dtype=np.float32)).reshape(*ne[::-1])
            Hs, ns = hessians(a, t.name, W)
            W = W.reshape(-1, ne[1], ne[0])
            raw = np.array(t.data, dtype=np.uint8).reshape(W.shape[0], -1, gguf.GGML_QUANT_SIZES[t.tensor_type][1])
            b0 = b1 = 0.0
            # an expert few words picked keeps llama-quantize's rounding: on the other experts' average it came out 1.7x
            # worse in a synthetic test, and nothing in the measured text would show it
            live = [e for e in range(len(W)) if ns[e] >= a.min_rows]
            lone = len(W) - len(live)
            few += lone
            if W.shape[0] == 1 and W.shape[1] > ROWS and live:  # an output layer has a row a word, 150,000 and more. Rows don't hang on each other
                h = Hs([0])
                for i in range(0, W.shape[1], ROWS):
                    at = slice(i * (raw.shape[1] // W.shape[1]), (i + ROWS) * (raw.shape[1] // W.shape[1]))
                    raw[0, at], x0, x1 = improve(kind, raw[0, at], W[:, i : i + ROWS], h, a.device, a.sweeps, a.damp)
                    b0 += float(x0.sum()) * ns[0]
                    b1 += float(x1.sum()) * ns[0]
                live = []
            for i in range(0, len(live), a.batch):
                es = live[i : i + a.batch]
                bl = raw[es]
                new, x0, x1 = improve(kind, bl.reshape(-1, bl.shape[-1]), W[es], Hs(es), a.device, a.sweeps, a.damp)
                raw[es] = new.reshape(bl.shape)
                nn = torch.tensor([ns[e] for e in es])
                b0 += float((x0.cpu() * nn).sum())
                b1 += float((x1.cpu() * nn).sum())
            note_ = {"name": t.name, "type": kind, "before": b0, "after": b1, "few": lone}
            if a.share or a.keep:
                put(shares, t.name, kind, raw.tobytes(), note_, hangs_on)
            if a.share:
                rows.append({"name": t.name})
                print(f"iq_round: {t.name} {kind} error x{b1 / max(b0, 1e-30):.3f}, {time.time() - t0:.1f} s", flush=True)
                continue
            f.seek(int(t.data_offset))
            f.write(raw.tobytes())
            f.flush()
            os.fsync(f.fileno())  # the note comes after the weights are really on the disk
            rows.append({"name": t.name, "type": kind, "before": b0, "after": b1})
            note.write(json.dumps(note_) + "\n")
            note.flush()
            print(f"iq_round: {t.name} {kind} error x{b1 / max(b0, 1e-30):.3f}, {time.time() - t0:.1f} s", flush=True)
    if a.share:
        print(f"iq_round: share {a.share} is done, {len(rows)} tensors in {shares}")
        return
    if not rows:
        os.remove(tmp)
        os.remove(notes)
        sys.exit("iq_round: no tensor to work on (types, names or Hessians don't match)")
    if os.path.getsize(tmp) != os.path.getsize(a.file):
        sys.exit("iq_round: the file changed size")
    os.replace(tmp, a.out)
    os.remove(notes)
    if not a.keep:
        shutil.rmtree(shares, ignore_errors=True)
    g = float(np.exp(np.mean([np.log(max(r["after"], 1e-30) / max(r["before"], 1e-30)) for r in rows])))
    if a.report:
        json.dump(
            {"tensors": rows, "skipped": skipped, "rare_experts_left": few, "mean_ratio": g},
            open(a.report, "w"),
            indent=1,
        )
    print(
        f"iq_round: {len(rows)} tensors, mean error x{g:.3f}; {len(skipped)} left as they are (other types, or no Hessian); {few} matrices that read too few words left as they were"
    )


if __name__ == "__main__":
    main()
