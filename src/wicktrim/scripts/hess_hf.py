#!/usr/bin/env python3
r"""Measure how much each weight matters: the two-sided statistics behind the prices and the rounding.

For every linear layer of the full-size Hugging Face model this collects
  H_in  = E[x x^T], x the layer's input (what GPTQ and LDLQ use), and
  H_out = E[g g^T], g the gradient at the layer's output (the second side, from YAQA: H ~ H_out (x) H_in).
g comes from labels sampled from the model's own next-word odds, so H_out is the Fisher, the expected curvature of the
KL divergence at the full weights (YAQA's Sketch-A). With --spans each word's gradient is weighted, so H_out counts only
words the model had to choose itself (wick_mask.py). We call that the Masked Job Fisher, MJF.

  hess_hf.py --model hf_dir --text train.txt --out hess/ [--spans spans.json] [--chunks 64 --ctx 512 --devices 2] \
             (--gguf-arch qwen3 | --match-gguf base.gguf)

Output: one file per tensor, hess/<gguf name>.pt, holding {H_in, H_out, n}. Experts have one of each per expert.

Names. --gguf-arch maps module names with gguf-py's table. --match-gguf finds each weight's GGUF tensor by its values
instead (same layer, same shape, cosine over 0.999 on a sample of rows). That works for models gguf-py has no table for,
and a converter that reorders or fuses rows can't slip a wrong pairing through. A weight with no match is left out.

Experts. Transformers stores them as 3D blocks (gate_up_proj [E, 2I, H], down_proj [E, H, I]). Their forward is swapped
for one that records each expert's own H_in and H_out from the rows routed to it. These sums are big (several GB a layer),
so --expert-gb caps them per card: the layers that fit are recorded and saved, then the text is read again for the next.

Where to start reading: main() at the bottom, then recording_forward() (experts), fwd()/bwd() inside main() (ordinary
layers) and read_text(), which runs one chunk forward and back.
"""

import argparse, contextlib, gc, itertools, subprocess, sys, json, os, re, time, types

import torch
import torch.nn.functional as F


def gguf_names(model, arch, n_layers):
    import gguf

    arch_id = next(k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == arch)
    tm = gguf.get_tensor_name_map(arch_id, n_layers)
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            g = tm.get_name(name + ".weight", try_suffixes=(".weight",))
            if g and g.startswith("blk."):
                out[name] = g if g.endswith(".weight") else g + ".weight"
    return out


def expert_modules(model):
    """modules holding a layer's experts as 3D blocks"""
    out = {}
    for name, mod in model.named_modules():
        gu, dn = getattr(mod, "gate_up_proj", None), getattr(mod, "down_proj", None)
        up = "gate_up_proj"
        if gu is None:
            gu, up = getattr(mod, "up_proj", None), "up_proj"  # experts with no gate (Nemotron-H: ReLU squared)
        if (
            isinstance(gu, torch.nn.Parameter)
            and isinstance(dn, torch.nn.Parameter)
            and gu.dim() == 3
            and dn.dim() == 3
        ):
            mod._up_attr = up
            out[name] = mod
    return out


def upw(mod, part="gate_up_proj"):
    """the expert block for a part: "gate_up_proj" (the key used throughout) is up_proj on models whose experts have no gate"""
    return getattr(mod, getattr(mod, "_up_attr", "gate_up_proj") if part == "gate_up_proj" else part)


def match_names(model, base, log=print):
    """{hf module name: gguf name} for Linear weights, {hf experts module: {"gate_up": name, "down": name}} by value"""
    import numpy as np, gguf
    from gguf.quants import dequantize

    r = gguf.GGUFReader(base)
    by_blk = {}

    def dims(t):  # some files write every weight with 4 dimensions, 1s at the end
        ne = [int(x) for x in t.shape]
        while len(ne) > 1 and ne[-1] == 1:
            ne.pop()
        return ne

    for t in r.tensors:
        m = re.match(r"blk\.(\d+)\.", t.name)
        if m and len(dims(t)) in (2, 3):
            by_blk.setdefault(int(m[1]), []).append(t)
        elif not m and len(dims(t)) == 2 and t.name.endswith(".weight") and "_embd" not in t.name:
            by_blk.setdefault(None, []).append(t)  # outside the layers: the output layer, and what stands around a model's loop

    def rows(t, n=64, start=0):  # n rows from start (expert 0 for 3D) as float32, without reading the whole tensor
        ne = dims(t)
        K = ne[0]
        raw = np.asarray(t.data)
        per_row = raw.size // (int(np.prod(ne[1:])))
        flat = raw.reshape(-1, per_row)[start : start + n]
        return np.array(dequantize(flat, t.tensor_type), np.float32).reshape(-1, K)

    def lshape(t):
        return tuple(reversed(dims(t)))

    def cos(a, b):
        a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    lin, exp, used = {}, {}, set()

    def find(blk, shape, sample):
        best = (0.0, None)
        for t in by_blk.get(blk, []):
            if t.name in used or lshape(t) != shape:
                continue
            c = cos(rows(t, sample.shape[0]), sample)
            if c > best[0]:
                best = (c, t.name)
        return best

    for name, mod in model.named_modules():
        m = re.search(r"layers\.(\d+)\.", name + ".")
        blk = int(m[1]) if m else None
        if isinstance(mod, torch.nn.Linear) and mod.weight.dim() == 2:
            w = mod.weight.detach()[:64].float().cpu().numpy()
            c, g = find(blk, tuple(mod.weight.shape), w)
            if not (g and c > 0.999) and name.endswith("linear_attn.out_proj"):
                # the converter reorders this weight's columns (V heads from grouped by K head to tiled), so its
                # rows match only once the same reorder is applied
                idx = v_head_order(model.config, mod.weight.shape[1])
                if idx is not None:
                    c, g = find(blk, tuple(mod.weight.shape), w[:, idx.numpy()])
                    if g and c > 0.999:
                        COL_PERM[name] = idx
            if g and c > 0.999:
                lin[name] = g
                used.add(g)
            elif name.endswith("linear_attn.out_proj"):
                log(f"hess_hf: {name}: no GGUF tensor matches (best cosine {c:.4f})")
        elif m and name in expert_modules_cache:
            d = {}
            for part in ("gate_up_proj", "down_proj"):
                p = upw(mod, part).detach()
                c, g = find(blk, tuple(p.shape), p[0, :64].float().cpu().numpy())
                if g and c > 0.999:
                    d[part] = g
                    used.add(g)
                else:
                    log(f"hess_hf: {name}.{part}: no GGUF tensor matches (best cosine {c:.4f})")
            if d:
                exp[name] = d
    match_segments(model, by_blk, used, lin, exp, rows, lshape, cos, log)
    return lin, exp


SEGS = {}  # {gguf name: [(hf linear, first row, end row), ...]}: a GGUF tensor made of row spans of HF linears


def match_segments(model, by_blk, used, lin, exp, rows, lshape, cos, log):
    """Converters fuse and split rows, so matching whole shapes misses some weights. In Qwen 4, attn_qkv_gate = in_proj_qkv +
    in_proj_z, ssm_beta_alpha = in_proj_b + in_proj_a and hc_*_down_inject = input_mix_weight_down + block_inject_weight,
    while index_qk_proj splits into indexer q + k and the experts' gate_up_proj [E, 2I, H] into ffn_gate_exps + ffn_up_exps.
    Without this step two thirds of a mixture-of-experts model's weights would get no statistics.
    Each left-over GGUF tensor is rebuilt from row spans of left-over HF weights with the same input width. A span starts
    where its first row matches, and every row of it must then match one HF row (cosine over 0.999), which also finds the
    converter's row order. The spans share one input, so H_in is the HF weight's own. H_out is cut to each span in the GGUF's
    row order; cross terms between fused parts are left out.
    """

    parts = {}  # hf part -> (weight, is expert part); expert parts are "module:gate_up_proj"
    mapped_exp = {f"{k}:{p}" for k, d in exp.items() for p in d}
    for name, mod in model.named_modules():
        m = re.search(r"layers\.(\d+)\.", name + ".")
        if not m:
            continue
        if isinstance(mod, torch.nn.Linear) and mod.weight.dim() == 2 and name not in lin:
            parts[name] = (int(m[1]), mod.weight, False)
        elif name in expert_modules_cache:
            for p in ("gate_up_proj", "down_proj"):
                if f"{name}:{p}" not in mapped_exp:
                    parts[f"{name}:{p}"] = (int(m[1]), upw(mod, p), True)
    taken = {k: [0] for k in parts}  # row starts worth trying in each part: 0 and the ends of spans already taken

    def sample(w, is_exp, r0, n):
        x = w.detach()[0, r0 : r0 + n] if is_exp else w.detach()[r0 : r0 + n]
        return x.float().cpu().numpy()

    def row_order(t, off, w, is_exp, r0, n):
        """GGUF rows off.. = HF rows r0 + order (None: in order), or False when a row has no match"""
        G = torch.from_numpy(rows(t, n, off))
        Hh = torch.from_numpy(sample(w, is_exp, r0, n))
        G = G / G.norm(dim=1, keepdim=True).clamp(min=1e-30)
        Hh = Hh / Hh.norm(dim=1, keepdim=True).clamp(min=1e-30)
        order = torch.empty(n, dtype=torch.long)
        for i in range(0, n, 2048):
            best = (G[i : i + 2048] @ Hh.T).max(dim=1)
            if (best.values < 0.999).any():
                return False
            order[i : i + 2048] = best.indices
        if len(order.unique()) != n:
            return False
        return None if bool((order == torch.arange(n)).all()) else order

    found = {}
    for _ in range(4):  # a split part's second span can only start where its first span ended
        for blk, ts in by_blk.items():
            for t in ts:
                if t.name in used or t.name in found:
                    continue
                sh = lshape(t)
                is3 = len(sh) == 3
                N, K = sh[-2], sh[-1]
                segs, off = [], 0
                while off < N:
                    hit = None
                    for k, (b, w, is_exp) in parts.items():
                        if b != blk or is_exp != is3 or w.shape[-1] != K or (is3 and w.shape[0] != sh[0]):
                            continue
                        for r0 in taken[k]:
                            n = min(N - off, w.shape[-2] - r0)
                            if n <= 0:
                                continue
                            if cos(rows(t, 1, off), sample(w, is_exp, r0, 1)) < 0.999:
                                continue
                            order = row_order(t, off, w, is_exp, r0, n)
                            if order is not False:
                                hit = (k, r0, r0 + n, order)
                                break
                        if hit:
                            break
                    if not hit:
                        segs = None
                        break
                    segs.append(hit)
                    off += hit[2] - hit[1]
                if segs:
                    found[t.name] = segs
                for k, r0, r1, _ in segs or []:
                    if r1 not in taken[k]:
                        taken[k].append(r1)
    for g, segs in found.items():
        used.add(g)
        if parts[segs[0][0]][2]:  # experts: one span of one part
            mod, p = segs[0][0].split(":")
            exp.setdefault(mod, {}).setdefault(p, []).append((g,) + segs[0][1:])
        else:
            SEGS[g] = segs
        log(
            f"hess_hf: {g} = "
            + " + ".join(f"{k}[{a}:{b}{' reordered' if o is not None else ''}]" for k, a, b, o in segs)
        )
    for k, (b, w, is_exp) in parts.items():
        if not any(k == s_[0] for segs in found.values() for s_ in segs) and not k.endswith("_gate"):
            log(f"hess_hf: {k}: no GGUF tensor matches, even in row spans")


class Parts:
    """The output head and the word embeddings, which sit outside the layers. For every position read, this keeps the last
    hidden state (the head's input) and the gradient at the word's embedding, in main memory in 16 bits. They were
    used to calculate prices until Dec 24 2026; part_sweep.py measures these two parts now.
    """

    def __init__(self, m):
        self.m, self.head, self.emb = m, m.get_output_embeddings(), m.get_input_embeddings()
        self.on, self.h = False, None
        self.rows = {k: [] for k in ("h", "g", "ids", "w")}
        self.scale = {}
        if self.head is not None:
            self.head.register_forward_pre_hook(self.see)

    def see(self, mod, args):
        if self.on:
            self.h = args[0].detach().reshape(-1, args[0].shape[-1])

    def fit(self, what, a, b):
        """b = s a, or None when it isn't (a model that bends its odds after the head, or changes a word's embedding on the way in)"""
        a, b = a.double().flatten(), b.double().flatten()
        s = float(a @ b / (a @ a).clamp(min=1e-30))
        off = float((b - s * a).norm() / b.norm().clamp(min=1e-30))
        if off > 0.02:
            print(
                f"hess_hf: the {what} can't be priced: its output is not its weights times its input ({off:.1%} off)",
                flush=True,
            )
            s = None
        self.scale[what] = s

    def keep(self, ids, e, logits, w):
        if not self.scale:
            i = slice(0, 64)
            self.fit(
                "embeddings",
                self.emb.weight.detach()[ids[i].to(self.emb.weight.device)].float().cpu(),
                e.detach()[0, i].float().cpu(),
            )
            if self.head is None or self.h is None or len(self.h) != len(ids):
                self.scale["head"] = None
                print("hess_hf: the head can't be priced: it was not run once a word", flush=True)
            else:
                self.fit(
                    "head",
                    F.linear(self.h[i].to(self.head.weight), self.head.weight).float().cpu(),
                    logits.detach()[i].float().cpu(),
                )
        if self.h is not None and len(self.h) == len(ids):
            self.rows["h"].append(self.h.bfloat16().cpu())
        self.rows["g"].append(e.grad[0].bfloat16().cpu())
        self.rows["ids"].append(ids.int().cpu())
        self.rows["w"].append(w.float().cpu())
        self.h = None

    def save(self, path, tokens):
        if not self.rows["ids"]:
            raise SystemExit("hess_hf: --parts: no chunk was read")
        d = {k: torch.cat(v) for k, v in self.rows.items() if v}
        d.update(scale=self.scale, tokens=tokens)
        torch.save(d, path + ".part")
        os.replace(path + ".part", path)
        print(
            f"hess_hf: head and embedding rows saved: {len(d['ids'])} words, {os.path.getsize(path) / 1e9:.2f} GB",
            flush=True,
        )


expert_modules_cache = {}
# The job type of each row of the chunk being read (calib_text.py's "kinds"), and how many types there are. With them every
# expert also tallies, per type, the first-order cost of losing it: the sum over its rows of (g . y)^2, g the gradient at its
# output y. WickTrim's plans don't use this tally yet
ROW_KIND = [None]
N_KIND = [0]
KIND_NAMES = []
COL_PERM = {}  # {hf module: column order of its GGUF tensor}: GGUF column j is HF column idx[j], so H_in -> H_in[idx][:, idx]


def note_rows(d, x):
    """count the rows that say something new. A matrix that reads the loop's own number, not a word, gets the same few rows in every chunk: two at two loops,
    however long the text. iq_round.py leaves a matrix with few rows alone, so this is the number it has to see"""
    if len(x) > 8:
        d["own"] += len(x)
        return
    for v in x.cpu().numpy():
        if len(d["kinds"]) < 4096:
            d["kinds"].add(v.tobytes())
        else:
            d["own"] += 1


def rows_of(d):
    return d["own"] + len(d["kinds"])


def in_passes(sizes, room):
    """names in runs whose sums fit together: sizes {name: (device, GB)}, room {device: GB}. What is bigger than the room alone still gets a pass"""
    out, used = [], {}
    for name, (dev, gb) in sizes.items():
        if not out or used.get(dev, 0) and used[dev] + gb > room[dev]:
            out.append([])
            used = {}
        out[-1].append(name)
        used[dev] = used.get(dev, 0) + gb
    return out or [[]]


def only_experts(exps, only):
    """Keep the expert parts whose GGUF names match. A part split over several GGUF tensors (Qwen 4's gate_up_proj is
    ffn_gate_exps + ffn_up_exps) is matched name by name, so patterns with ^ and $ work.
    """
    out = {}
    for k, d in exps.items():
        for p, g in d.items():
            g2 = g if isinstance(g, str) else [x for x in g if re.search(only, x[0])]
            if g2 and (not isinstance(g2, str) or re.search(only, g2)):
                out.setdefault(k, {})[p] = g2
    return out


def even_layers(sizes, n):
    """cut a row of layers (bytes each) into n runs, one a card, as even as they go: the least sum of squared card loads.
    Returns the card of each layer"""
    L = len(sizes)
    cum = [0]
    for x in sizes:
        cum.append(cum[-1] + x)
    best = [[float("inf")] * (L + 1) for _ in range(n + 1)]
    cut = [[0] * (L + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for c in range(1, n + 1):
        for j in range(L + 1):
            for i in range(j + 1):
                v = best[c - 1][i] + float(cum[j] - cum[i]) ** 2
                if v < best[c][j]:
                    best[c][j], cut[c][j] = v, i
    card = [0] * L
    j = L
    for c in range(n, 0, -1):
        for i in range(cut[c][j], j):
            card[i] = c - 1
        j = cut[c][j]
    return card


def even_device_map(cls, path, n):
    """A device_map by real size. Qwen 4 lists its 41 GB n-gram table in _no_placement_params, so transformers' "balanced" map
    counts it as nothing and puts 103 GB on card 0 and 8 GB on card 1. None: leave it to accelerate.
    """
    from accelerate import init_empty_weights
    from transformers import AutoConfig

    with init_empty_weights():
        m = cls.from_config(AutoConfig.from_pretrained(path))
    size = lambda mod: sum(p.numel() for p in mod.parameters()) + sum(b.numel() for b in mod.buffers())
    lists = [
        (size(mod), name, mod)
        for name, mod in m.named_modules()
        if isinstance(mod, torch.nn.ModuleList) and re.search(r"(^|\.)layers$", name)
    ]
    if not lists:
        return None
    _, lname, layers = max(lists, key=lambda t: t[0])
    if len(layers) < n:
        return None
    out, before, after = {}, [], []

    def walk(
        mod, pre
    ):  # everything outside the layer list: what comes before it goes with the first layer, the rest with the last
        seen = False
        for k, _ in list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
            before.append((pre + k, 0))
        for k, ch in mod.named_children():
            full = pre + k
            if full == lname:
                seen = True
            elif lname.startswith(full + "."):
                walk(ch, full + ".")
                seen = True
            else:
                (after if seen else before).append((full, size(ch)))

    walk(m, "")
    emb = m.get_input_embeddings()
    head = m.get_output_embeddings()
    if head is not None and emb is not None and head.weight is emb.weight:  # tied: the head sits with the token table
        hn = next(k for k, mod in m.named_modules(remove_duplicate=False) if mod is head)
        after = [x for x in after if x[0] != hn]
        before.append((hn, 0))
    sz = [size(x) for x in layers]
    sz[0] += sum(b for _, b in before)
    sz[-1] += sum(b for _, b in after)
    card = even_layers(sz, n)
    for k, _ in before:
        out[k] = card[0]
    for i, c in enumerate(card):
        out[f"{lname}.{i}"] = c
    for k, _ in after:
        out[k] = card[-1]
    load = [sum(x for x, c in zip(sz, card) if c == i) * 2 / 1e9 for i in range(n)]
    print(
        "hess_hf: layers placed by size: "
        + ", ".join(f"cuda:{i} {card.count(i)} layers {g:.0f} GB" for i, g in enumerate(load)),
        flush=True,
    )
    return out


def v_head_order(config, n):
    """the column order llama.cpp's converter gives a linear-attention out_proj (_reorder_v_heads, dim -1), or None"""
    cfg = getattr(config, "text_config", None) or config
    nk, nv = getattr(cfg, "linear_num_key_heads", None), getattr(cfg, "linear_num_value_heads", None)
    if not nk or not nv or nv == nk or nv % nk or n % nv:
        return None
    return torch.arange(n).reshape(nk, nv // nk, n // nv).permute(1, 0, 2).reshape(n)


def recording_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers' loop over the experts, recording each expert's own statistics while recording is on"""
    rec = getattr(self, "_rec", None)
    final = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    if getattr(self, "_up_attr", "gate_up_proj") == "up_proj":
        act = self.act_fn  # no gate: act(up x)
    else:
        act = (
            self._apply_gate
            if hasattr(self, "_apply_gate")
            else (lambda gu: self.act_fn(gu.chunk(2, dim=-1)[0]) * gu.chunk(2, dim=-1)[1])
        )
    W_up = upw(self)
    hope = rec.get("hope") if rec is not None else None
    if hope is not None:
        norms = torch.zeros(top_k_index.shape, device=hidden_states.device, dtype=torch.float32)
    for e in hit:
        e = int(e[0])
        if e == self.num_experts:
            continue
        pos, tok = torch.where(mask[e])
        x = hidden_states[tok]
        gu = F.linear(x, W_up[e])
        h = act(gu)
        y = F.linear(h, self.down_proj[e])
        if hope is not None:
            norms[tok, pos] = y.detach().float().norm(dim=-1).nan_to_num(0.0, 0.0, 0.0)
        if rec is not None:
            xf, hf = x.detach().float(), h.detach().float()
            ok = torch.isfinite(xf).all(1) & torch.isfinite(hf).all(1)  # rows past a non-finite value are left out
            if not ok.all():
                xf, hf = xf[ok], hf[ok]
            for part, v in (("gate_up_proj", xf), ("down_proj", hf)):
                if part in rec["parts"]:
                    rec[part]["H_in"][e].addmm_(v.T, v)
            rec["n"][e] += xf.shape[0]
            if rec["out"] and gu.requires_grad:
                kd = (
                    ROW_KIND[0].to(tok.device)[tok].to(gu.device) if ROW_KIND[0] is not None and "kind" in rec else None
                )

                def hk(part, val, e=e, kd=kd):
                    def f(g):
                        g = g.detach().reshape(-1, g.shape[-1]).float()
                        if kd is not None:  # per row (g . y)^2, summed by job type
                            sc = (
                                (g * val.detach().reshape(-1, val.shape[-1]).float())
                                .sum(-1)
                                .pow(2)
                                .nan_to_num(0.0, 0.0, 0.0)
                            )
                            rec["kind"][part][e].index_add_(
                                0, kd, sc.to(rec["kind"][part].dtype).to(rec["kind"][part].device)
                            )
                        g = g[torch.isfinite(g).all(1)]
                        rec[part]["H_out"][e].addmm_(g.T, g)
                        if part == rec["parts"][-1]:
                            rec["n_out"][e] += g.shape[0]

                    return f

                for part, v in (("gate_up_proj", gu), ("down_proj", y)):
                    if part in rec["parts"]:
                        v.register_hook(hk(part, v.detach()))
        y = y * top_k_weights[tok, pos, None]
        final.index_add_(0, tok, y.to(final.dtype))
    if hope is not None:
        hope_add(hope, top_k_index, top_k_weights, norms, self.num_experts)
    return final.to(hidden_states.dtype)


def hope_add(st, idx, gates, norms, E):
    """HOPE's calibration statistics (Tseng, Kaul, Zancato, Xia, Soatto, arXiv 2609.18916, Apache-2.0; the same sums as its
    calibrate.py) for one call: per expert the gate, the output norm and their products, and per pair of experts the words
    both were picked for and the sum of gate_i gate_j |y_i| |y_j|. Every word counts, as in HOPE. WickTrim's plans don't use
    these yet; they are saved so that choosing experts to cut later needs no new pass.
    """
    with torch.no_grad():
        ti = idx.reshape(-1, idx.shape[-1])
        ok = (ti < E).float()
        ti = ti.clamp(max=E - 1)
        g = gates.reshape(ti.shape).float() * ok
        nr = norms.reshape(ti.shape).float() * ok
        dv = st["coselect_counts"].device
        oh = lambda v: torch.zeros(ti.shape[0], E, device=ti.device, dtype=torch.float32).scatter_add_(1, ti, v)
        C, Wn = oh(ok), oh(g * nr)
        st["coselect_counts"] += (C.T @ C).to(dv, torch.float64)
        st["norm_prod_sums"] += (Wn.T @ Wn).to(dv, torch.float64)
        for k, v in (
            ("gate_sums", g),
            ("norm_sums", nr),
            ("norm_square_sums", nr * nr),
            ("gate_norm_sums", g * nr),
            ("gate_norm_square_sums", (g * nr) ** 2),
        ):
            st[k] += oh(v).sum(0).to(dv, torch.float64)
        st["total_tokens"] += ti.shape[0]


def load_native(path, kw, attn):
    """Models that Transformers has no class for, through classes of ours: NVIDIA's Dory2 (dory2.py) and NemoChonk (Mistral 5 Nano)
    from Mistral's own folder (nemochonk.py). None for any other model.
    """
    import dory2

    if dory2.is_native(path):
        if len(kw.get("max_memory", [0])) > 1:
            raise SystemExit("hess_hf: Dory2 is read on one card (it is 8 GB): use --devices 1")
        m = dory2.load(path, "cuda" if torch.cuda.is_available() else "cpu", next((v for k, v in kw.items() if "dtype" in k), None))
        print(f"hess_hf: Dory2, {m.loops} loops a word", flush=True)
        return m
    try:
        p = json.load(open(os.path.join(path, "params.json")))
    except (OSError, ValueError):
        return None
    if not isinstance(p, dict) or "hybrid_layer_pattern" not in p:
        return None
    try:
        import nemochonk
    except ModuleNotFoundError as e:
        if e.name != "nemochonk":
            raise
        raise SystemExit(
            "hess_hf: this is Mistral's NemoChonk folder, and WickTrim does not have the model class for it (nemochonk.py) yet"
        )
    if not nemochonk.is_native(path):
        return None
    return nemochonk.load(
        path,
        "cuda" if torch.cuda.is_available() else "cpu",
        next((v for k, v in kw.items() if "dtype" in k), None),
        devices=len(kw.get("max_memory", [0])),
        attn=attn,
    )


def load_model(path, kw, attn="sdpa"):
    """The model with torch's fused attention (sdpa) where it has it. Eager attention keeps every layer's full tokens x tokens
    score matrix for the backward pass, which runs a card out of memory at 2048 tokens.
    """
    m = load_native(path, kw, attn)
    if m is not None:
        return m
    from transformers import AutoModelForCausalLM

    try:
        return load_model_as(AutoModelForCausalLM, path, kw, attn)
    except (ValueError, KeyError) as e:  # a picture-and-text checkpoint: the whole model
        from transformers import AutoModelForImageTextToText

        print(f"hess_hf: not a plain text model ({str(e)[:120]}), loading as picture-and-text", flush=True)
        return load_model_as(AutoModelForImageTextToText, path, kw, attn)


def checked(r):
    """from_pretrained(..., output_loading_info=True): stop when the checkpoint left weights unfilled. Transformers leaves them
    as empty memory, and the odds then come out as NaN.
    """
    m, info = r
    bad = {k: v for k, v in info.items() if k in ("missing_keys", "mismatched_keys") and v}
    if bad:
        raise SystemExit(
            f"hess_hf: the checkpoint did not fill every weight: { ({k: list(v)[:4] for k, v in bad.items()}) } "
            f"({sum(len(v) for v in bad.values())} in all)"
        )
    if info.get("unexpected_keys"):
        print(
            f"hess_hf: {len(info['unexpected_keys'])} checkpoint tensors not used, e.g. {list(info['unexpected_keys'])[:3]}",
            flush=True,
        )
    return m


def load_model_as(cls, path, kw, attn):
    if kw.get("device_map") == "balanced":
        try:
            dm = even_device_map(cls, path, len(kw["max_memory"]))
        except Exception as ex:
            dm = None
            print(
                f"hess_hf: cards filled by accelerate's balanced map ({type(ex).__name__}: {str(ex)[:120]})", flush=True
            )
        if dm:
            kw = {k: v for k, v in kw.items() if k != "max_memory"} | {"device_map": dm}
    if attn == "eager":
        return checked(cls.from_pretrained(path, attn_implementation="eager", output_loading_info=True, **kw))
    try:
        m = checked(cls.from_pretrained(path, attn_implementation=attn, output_loading_info=True, **kw))
    except (ValueError, ImportError, TypeError) as e:
        if "sdpa" not in str(e).lower() and "attn_implementation" not in str(e).lower():
            raise
        print(f"hess_hf: no sdpa attention for this model ({str(e)[:100]}), using eager", flush=True)
        return checked(cls.from_pretrained(path, output_loading_info=True, **kw))
    print(f"hess_hf: attention {getattr(m.config, '_attn_implementation', '?')}", flush=True)
    return m


def no_expert_weight_grads():
    """Transformers' grouped expert matmul (integrations/moe.py, the fallback without torch._grouped_mm) builds a full
    weight-sized gradient in its backward even when the weights need none, over 1 GB a call. Every weight here is frozen, so
    this gives back the input's gradient and an all-zero weight gradient that takes no memory.
    """
    if not hasattr(torch.ops, "transformers") or not hasattr(torch.ops.transformers, "grouped_mm_fallback_backward"):
        try:
            import transformers.integrations.moe  # noqa: F401  (registers the op)
        except Exception:
            return False

    def bwd(input, weight, offs, grad_output):
        gi = torch.zeros_like(input)
        s = 0
        for i, e in enumerate(offs.tolist()):
            if s != e:
                torch.mm(grad_output[s:e], weight[i].T, out=gi[s:e])
            s = e
        return gi, weight.new_zeros((1,) * weight.dim()).expand(weight.shape)

    try:
        torch.library.register_kernel("transformers::grouped_mm_fallback_backward", ("cpu", "cuda"), bwd)
        return True
    except Exception as ex:
        print(f"hess_hf: expert backward left as it is ({type(ex).__name__})", flush=True)
        return False


def p2p_check(n=20, mb=64):
    """Copy random data from card to card and back and compare it in main memory. Some rented machines with several cards offer
    peer access that returns zeros or garbage. Returns (peer access, copies right).
    """
    if torch.cuda.device_count() < 2:
        return None, True
    peer = torch.cuda.can_device_access_peer(0, 1)
    ok = True
    for i in range(n):
        x = torch.randn(mb * 2**18, device="cuda:0")
        y = x.to("cuda:1")
        z = y.to("cuda:0")
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        if not (torch.equal(x.cpu(), y.cpu()) and torch.equal(x.cpu(), z.cpu())):
            ok = False
            break
    return peer, ok


class _Done(Exception):
    pass


def card_proof():
    """--try-card: the real model, the real sizes and every piece of text went on the card, and this is the most it took. kit-common's kc_card_proof
    reads the line. A rehearsal on a small model can't show this: two rented runs ended for want of memory at sizes theirs had never seen"""
    if torch.cuda.is_available():
        n = max(range(torch.cuda.device_count()), key=torch.cuda.max_memory_allocated)
        print(f"PEAK {torch.cuda.max_memory_allocated(n) >> 20} of {torch.cuda.mem_get_info(n)[1] >> 20} MiB", flush=True)
    else:
        print("PEAK 0 of 0 MiB (no card)", flush=True)
    raise SystemExit(0)


def by_layer(m, x, rows, exps, start_rec, save_rec, acc, log=print, flush=None, mapped=(), stop_after=0):
    """H_in only, on one card, however little spare memory it has. The whole text goes through the model once as one batch. Each
    layer runs it `rows` chunks at a time and writes its output over its input, so between layers the card holds only the
    hidden states. An expert block's sums are made when its layer starts and saved when it ends. The final norm and the odds
    are never computed. Out of card memory: half the rows, from the start. Returns the seconds each layer took.
    """
    lists = [
        (len(mod), name, mod)
        for name, mod in m.named_modules()
        if isinstance(mod, torch.nn.ModuleList)
        and re.search(r"(^|\.)layers$", name)
        and any(k.startswith(name + ".") for k in list(exps) or list(mapped) or [name + "."])
    ]  # not a picture tower's
    if not lists:
        raise SystemExit("hess_hf: --by-layer found no layer list")
    _, lname, layers = max(lists, key=lambda t: t[0])
    B = x.shape[0]
    cuda = next(m.parameters()).is_cuda
    mine = [[k for k in exps if k.startswith(f"{lname}.{i}.")] for i in range(len(layers))]
    lost = [k for k in exps if not any(k in v for v in mine)]
    if lost:
        raise SystemExit(f"hess_hf: --by-layer: {len(lost)} expert blocks sit outside {lname}, e.g. {lost[0]}")
    cut = lambda v, i, j: (
        v[i:j]
        if torch.is_tensor(v) and v.dim() > 1 and v.shape[0] == B
        else type(v)(cut(u, i, j) for u in v)
        if type(v) in (tuple, list)
        else v
    )
    orig = [L.forward for L in layers]
    took = []
    sick = set()
    ran = []

    def wrap(i):
        def f(hidden_states, *args, **kw):
            t = time.time()
            if ran and i <= ran[-1]:  # this writes a layer's output over its input, and saves its sums when it ends: both are wrong on the second time around
                raise SystemExit(f"hess_hf: --by-layer: this model runs layer {i + 1} more than once a word (it loops). Leave --by-layer out")
            ran.append(i)
            if cuda and i and not stop_after:  # the first layer's peak counts what putting the whole text on the card took
                torch.cuda.reset_peak_memory_stats()
            for k in mine[i]:
                start_rec(k)
            for r in range(0, B, rows):
                y = orig[i](
                    hidden_states[r : r + rows],
                    *cut(args, r, r + rows),
                    **{k: cut(v, r, r + rows) for k, v in kw.items()},
                )
                y = y[0] if isinstance(y, (tuple, list)) else y
                ok = (
                    torch.isfinite(y).reshape(len(y), -1).all(1)
                )  # the sums skip rows that are not finite; many such chunks stop the run
                if not ok.all():
                    new = {r + j for j in (~ok).nonzero().flatten().tolist()} - sick
                    sick.update(new)
                    if new:
                        log(f"hess_hf: layer {i + 1}: not finite in chunk(s) {sorted(new)}", flush=True)
                    if len(sick) > max(1, B // 4):
                        raise SystemExit(f"hess_hf: {len(sick)} of {B} chunks not finite: too many")
                hidden_states[r : r + rows] = y
                del y
            for k in mine[i]:
                save_rec(k)
            if flush:
                flush(f"{lname}.{i}.")
            if cuda:
                torch.cuda.synchronize()
            took.append(time.time() - t)
            log(
                f"hess_hf: layer {i + 1}/{len(layers)}: {took[-1]:.1f} s, {B} chunks of {x.shape[1]}, {rows} at a time"
                + (
                    f", peak {torch.cuda.max_memory_allocated() / 2**30:.1f} of {torch.cuda.mem_get_info()[1] / 2**30:.1f} GiB"
                    if cuda
                    else ""
                ),
                flush=True,
            )
            if i + 1 == stop_after:
                card_proof()
            if i == len(layers) - 1:
                raise _Done
            return hidden_states

        return f

    dev = next(m.parameters()).device
    while True:
        try:
            for i, L in enumerate(layers):
                L.forward = wrap(i)
            with torch.no_grad():
                m(input_ids=x.to(dev), use_cache=False)
            raise SystemExit("hess_hf: --by-layer: the model finished without running its last layer")
        except _Done:
            break
        except torch.OutOfMemoryError as e:
            log(f"hess_hf: {str(e)[:300]}", flush=True)
            if rows <= 1:
                raise SystemExit("hess_hf: out of card memory at one chunk at a time")
        finally:
            for L, o in zip(layers, orig):
                L.forward = o
        for k in exps:
            expert_modules_cache[k]._rec = None
        acc.clear()
        took.clear()
        sick.clear()
        ran.clear()
        rows //= 2
        gc.collect()
        torch.cuda.empty_cache()
        log(f"hess_hf: out of card memory, {rows} chunks at a time now, from the start", flush=True)
    return took


_orig_to = torch.Tensor.to


def host_copies():
    """every card-to-card .to() goes through the processor's memory (slower, but never through peer access)"""

    def to(self, *args, **kwargs):
        try:
            dev = torch._C._nn._parse_to(*args, **kwargs)[0]
        except Exception:
            dev = None
        if dev is not None and dev.type == "cuda" and self.is_cuda and dev != self.device:
            if dev.index is None:
                dev = torch.device("cuda", torch.cuda.current_device())
            if dev != self.device:
                rest = {k: v for k, v in kwargs.items() if k not in ("device", "non_blocking")}
                args2 = [a for a in args if not isinstance(a, (torch.device, str, int))]
                t = _orig_to(self, "cpu")
                t = _orig_to(t, dev)
                return _orig_to(t, *args2, **rest) if (args2 or rest) else t
        return _orig_to(self, *args, **kwargs)

    torch.Tensor.to = to


def off_card(m, kind="cuda"):
    """while the model reads: what autograd saves for the backward pass waits in ordinary memory. Weights stay where they are"""
    fixed = {p.untyped_storage().data_ptr() for p in m.parameters()}

    def pack(t):
        if t.device.type != kind or t.untyped_storage().data_ptr() in fixed:
            return t
        c = torch.empty(t.shape, dtype=t.dtype, pin_memory=kind == "cuda")
        return t.device, c.copy_(t)

    return torch.autograd.graph.saved_tensors_hooks(pack, lambda s: s if torch.is_tensor(s) else s[1].to(s[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--spans",
        default=None,
        help="WickTrim: weight spans over --text (calib_text.py --spans-out); H_out counts only weighted words",
    )
    ap.add_argument("--chunks", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument(
        "--min-ctx",
        type=int,
        default=0,
        help="stop if card memory would push chunks under this many tokens (0: down to 128)",
    )
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--gguf-arch", default=None)
    ap.add_argument("--match-gguf", default=None, help="find GGUF names by value in this file (see above)")
    ap.add_argument(
        "--expert-gb", type=float, default=0.0, help="cap on expert sums per card, GB (0: half of the free card memory)"
    )
    ap.add_argument(
        "--only", default=None, help="record only GGUF names matching this regex (e.g. a few layers for a trial)"
    )
    ap.add_argument(
        "--parts",
        default=None,
        metavar="FILE",
        help="also save the output head's input and the gradient at each word's embedding, for study: "
        "each position's last hidden state, its gradient at the word embedding, its word and its weight. Reads back to the embeddings, whatever --only says",
    )
    ap.add_argument("--no-out", action="store_true", help="H_in only (LDLQ/GPTQ), no backward pass")
    ap.add_argument(
        "--spare-card",
        action="store_true",
        help="keep what the backward pass needs in ordinary memory instead of on the card. The same sums, somewhat slower",
    )
    ap.add_argument("--attn", default="sdpa", help="attention: sdpa (fused, little memory) or eager")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--half",
        default=None,
        choices=("A", "B"),
        help="read only the even (A) or odd (B) chunks, two disjoint halves of the same text",
    )
    ap.add_argument(
        "--copies",
        default="auto",
        choices=["auto", "direct", "host"],
        help="card-to-card copies: auto = through the processor when the peer test fails",
    )
    ap.add_argument(
        "--same-process",
        action="store_true",
        help="every expert pass in this process (default: passes after the first in a fresh one each)",
    )
    ap.add_argument(
        "--by-layer",
        type=int,
        default=0,
        metavar="ROWS",
        help="H_in only, one card: every chunk goes through the model together, ROWS at a time inside each "
        "layer, and a layer's expert sums live only while it runs. One read of the text, however small the card's spare room",
    )
    ap.add_argument(
        "--try-card",
        action="store_true",
        help="stop after the first piece (--by-layer: after two layers of every piece) and print the most card memory it took, at the run's real sizes",
    )
    ap.add_argument(
        "--group-names", default=None, help=argparse.SUPPRESS
    )  # a fresh process for one later pass: these expert blocks only, no dense sums
    a = ap.parse_args()
    if not (a.gguf_arch or a.match_gguf):
        raise SystemExit("hess_hf: give --gguf-arch or --match-gguf")
    if a.by_layer and not (a.no_out and a.devices <= 1):
        raise SystemExit("hess_hf: --by-layer needs --no-out and one card")
    if a.parts and (a.no_out or a.by_layer):
        raise SystemExit("hess_hf: --parts needs the backward pass")
    from transformers import AutoTokenizer

    os.makedirs(a.out, exist_ok=True)
    cuda = torch.cuda.is_available()
    import transformers

    new_kw = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (
        4,
        56,
    )  # "dtype" from 4.56, "torch_dtype" before
    kw = {("dtype" if new_kw else "torch_dtype"): torch.bfloat16 if cuda else torch.float32}
    # "balanced": the same share of the model on every card, so the first card keeps room for the backward pass and
    # the expert sums ("auto" fills card 0 first and runs out of memory there)
    if cuda and a.devices > 1:
        kw["device_map"] = "balanced"
        kw["max_memory"] = {i: int(torch.cuda.mem_get_info(i)[0] * 0.7) for i in range(a.devices)}
    if cuda and a.devices > 1 and a.copies != "direct":
        peer, ok = p2p_check()
        print(f"hess_hf: card-to-card copies: peer access {peer}, copies right {ok}", flush=True)
        if a.copies == "host" or not ok:
            host_copies()
            print("hess_hf: card-to-card copies go through the processor", flush=True)
    m = load_model(a.model, kw, a.attn)
    if cuda and a.devices <= 1:
        m = m.to("cuda:0")
    m.eval()
    [p.requires_grad_(False) for p in m.parameters()]
    no_expert_weight_grads()
    import dory2

    if dory2.is_native(a.model):
        tok = dory2.tokenizer(a.model)
    else:
        tok = AutoTokenizer.from_pretrained(
            a.model, trust_remote_code=(os.environ.get("WICKTRIM_TRUST_TOKENIZER") or os.environ.get("BOB_TRC_TOK")) == "1"
        )  # only a tokenizer that ships its own code needs this, and only when you allow it
    expert_modules_cache.update(expert_modules(m))
    if a.match_gguf:
        names, exps = match_names(m, a.match_gguf)
    else:
        names, exps = gguf_names(m, a.gguf_arch, m.config.num_hidden_layers), {}
    if a.only:
        names = {k: v for k, v in names.items() if re.search(a.only, v)}
        exps = only_experts(exps, a.only)
        for g_ in [g_ for g_ in SEGS if not re.search(a.only, g_)]:
            del SEGS[g_]
        exps = {k: d for k, d in exps.items() if d}
    if a.group_names is not None:
        keep = set(a.group_names.split(","))
        names = {}
        SEGS.clear()
        exps = {k: d for k, d in exps.items() if k in keep}
    if not names and not exps and not SEGS:
        raise SystemExit("hess_hf: no weight maps to a GGUF tensor")
    print(
        f"hess_hf: {len(names)} linears, {len(SEGS)} fused/split linears and {len(exps)} expert blocks mapped to GGUF names",
        flush=True,
    )
    head = next((k for k, mod in m.named_modules() if mod is m.get_output_embeddings()), None)
    if a.by_layer and (gone := [k for k in names if not re.search(r"layers\.\d+\.", k + ".")]):
        print(f"hess_hf: --by-layer reads the layers only, no sums for {', '.join(names.pop(k) for k in gone)}", flush=True)
    if a.no_out and head in names:  # its input is all that is wanted, and the odds of every word would be most of the work on a small model
        m.get_output_embeddings().forward = lambda x: x.new_zeros(*x.shape[:-1], 1)
    seg_hf = {k for segs in SEGS.values() for k, *_ in segs}
    # a fused tensor's later parts read the same input as its first: their H_in is never used (and hc's 8192-wide
    # inputs make it big), so only their H_out is summed
    seg_no_hin = (
        {k for segs in SEGS.values() for k, *_ in segs[1:]} - set(names) - {segs[0][0] for segs in SEGS.values()}
    )
    for name in exps:
        expert_modules_cache[name].forward = types.MethodType(recording_forward, expert_modules_cache[name])
    acc = {}

    def fwd(name):
        def f(mod, inp, out):
            if not rec_dense[0] or name not in dense_now:
                return
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            x = x[torch.isfinite(x).all(1)]
            if name in seg_no_hin:
                acc.setdefault(name, {"H_in": None, "H_out": None, "n": 0, "n_out": 0, "own": 0, "kinds": set()})
                return
            if name not in acc:  # made once: a wide layer's square is over half a GB
                acc[name] = {"H_in": torch.zeros(x.shape[1], x.shape[1], device=x.device), "H_out": None, "n": 0, "n_out": 0, "own": 0, "kinds": set()}
            d = acc[name]
            d["H_in"].addmm_(x.T, x)
            d["n"] += x.shape[0]
            note_rows(d, x)

        return f

    def bwd(name):
        def f(mod, gin, gout):
            if not rec_dense[0] or name not in dense_now:
                return
            g = gout[0].detach().reshape(-1, gout[0].shape[-1]).float()
            g = g[torch.isfinite(g).all(1)]
            d = acc[name]
            if d["H_out"] is None:
                d["H_out"] = torch.zeros(g.shape[1], g.shape[1], device=g.device)
            d["H_out"].addmm_(g.T, g)
            d["n_out"] += g.shape[0]

        return f

    rec_dense = [True]
    dense_now = set()  # the ordinary matrices this pass sums
    first_pass = [True]
    hooks = []
    for name, mod in m.named_modules():
        if name in names or name in seg_hf:
            hooks.append(mod.register_forward_hook(fwd(name)))
            if not a.no_out and name != head:  # the head's output side is as wide as the vocabulary: its square does not fit anywhere
                hooks.append(mod.register_full_backward_hook(bwd(name)))
    # with --only, the backward pass starts at the
    # first measured layer. Nothing before it is measured, so the sums stay the same and those layers keep no memory
    late = None
    parts = Parts(m) if a.parts and a.group_names is None else None
    if (a.only or a.group_names is not None) and not a.no_out and not a.by_layer and not parts:
        at = [re.search(r"layers\.(\d+)\.", k + ".") for k in (*names, *exps, *seg_hf) if k != head]
        first = min(int(x[1]) for x in at) if at and all(at) else 0
        late = (
            next((mod for nm, mod in m.named_modules() if re.search(rf"(^|\.)layers\.{first}$", nm)), None)
            if first
            else None
        )
    if late is not None:
        begun = []  # a looped layer comes by again: cut there a second time, the loops before would get no gradient
        hooks.append(m.register_forward_pre_hook(lambda *_: begun.clear()))

        def begin(mod, args):
            if begun:
                return
            begun.append(1)
            if args and torch.is_tensor(args[0]) and torch.is_grad_enabled():
                return (args[0].detach().requires_grad_(True), *args[1:])

        hooks.append(late.register_forward_pre_hook(begin))
        print(f"hess_hf: backward from layer {first} on", flush=True)
    text = open(a.text, encoding="utf-8").read()
    if a.spans:  # WickTrim: each predicted word weighs by what the model could get wrong there (wick_mask.py)
        import wick_mask

        enc = tok(text, return_offsets_mapping=True)
        ids = torch.tensor(enc["input_ids"])
        offs = enc.get("offset_mapping")
        if offs is None:
            # Qwen 4's own tokenizer gives no character offsets. The same vocabulary as a fast
            # tokenizer (tokenizer-compat/tokenizer.json, the one the GGUF was made from) gives them, and must give the
            # very same ids on the whole text, or the run stops
            from transformers import PreTrainedTokenizerFast

            tf = os.path.join(a.model, "tokenizer-compat", "tokenizer.json")
            if not os.path.exists(tf):
                raise SystemExit(
                    "hess_hf: the tokenizer gives no offsets and there is no tokenizer-compat/tokenizer.json"
                )
            tfast = PreTrainedTokenizerFast(tokenizer_file=tf)
            e2 = tfast(text, return_offsets_mapping=True, add_special_tokens=False)
            if list(e2["input_ids"]) != list(enc["input_ids"]):
                e2 = tfast(text, return_offsets_mapping=True)  # if the model's adds its specials
            if list(e2["input_ids"]) != list(enc["input_ids"]):
                same = next(
                    (i for i, (x, y) in enumerate(zip(e2["input_ids"], enc["input_ids"])) if x != y),
                    min(len(e2["input_ids"]), len(enc["input_ids"])),
                )
                raise SystemExit(
                    f"hess_hf: tokenizer-compat gives other ids than the model's tokenizer (first at token {same} of {len(enc['input_ids'])})"
                )
            offs = e2["offset_mapping"]
            print("hess_hf: offsets from tokenizer-compat/tokenizer.json (same ids)", flush=True)
        sp = json.load(open(a.spans))["spans"]
        wts = torch.tensor(wick_mask.token_weights(offs, [tuple(x) for x in sp]), dtype=torch.float32)
        sj = json.load(open(a.spans))
        if sj.get(
            "kinds"
        ):  # the job type of each token's word (the next word's, as the weights: position p predicts p+1)
            KIND_NAMES[:] = sj["kind_names"]
            N_KIND[0] = len(KIND_NAMES)
            tkind = torch.tensor(
                [int(k) for k in wick_mask.token_weights(offs, [tuple(x) for x in sj["kinds"]], default=-1)],
                dtype=torch.long,
            )
            tkind[tkind < 0] = KIND_NAMES.index("plain") if "plain" in KIND_NAMES else 0
            print(
                f"hess_hf: job types: {len(KIND_NAMES)} ({', '.join(KIND_NAMES[:6])}{', ...' if len(KIND_NAMES) > 6 else ''})",
                flush=True,
            )
        else:
            tkind = None
        print(f"hess_hf: spans: {float((wts > 0).float().mean()) * 100:.1f}% of the words count", flush=True)
    else:
        ids = torch.tensor(tok(text)["input_ids"])
        wts = None
        tkind = None
    n = min(a.chunks, len(ids) // a.ctx)
    if n < 1:
        raise SystemExit(f"hess_hf: the text has {len(ids)} tokens, less than one chunk of {a.ctx}")
    dev0 = next(m.parameters()).device
    t0 = time.time()
    torch.manual_seed(a.seed)  # the sampled labels (H_out) are the same on every run
    emb = m.get_input_embeddings()

    bad = []  # chunks whose next-word odds went non-finite (no backward pass; only their finite rows count for H_in)

    def diagnose(x):
        """the first module (in running order) whose output is not finite, where along the chunk, and how big its input was"""
        found = []

        def hk(name):
            def f(mod, inp, out):
                if found:
                    return
                o = out[0] if isinstance(out, (tuple, list)) else out
                if torch.is_tensor(o) and o.is_floating_point() and not torch.isfinite(o).all():
                    i = inp[0] if inp and torch.is_tensor(inp[0]) else None
                    bad_pos = (
                        (~torch.isfinite(o.float())).reshape(o.shape[0], o.shape[1], -1).any(-1)[0].nonzero()
                        if o.dim() >= 2
                        else None
                    )
                    found.append(
                        f"{name} ({type(mod).__name__}): first non-finite position {int(bad_pos[0]) if bad_pos is not None and len(bad_pos) else '?'}"
                        f", input max |x| {float(i.float().abs().nan_to_num(0).max()) if i is not None else float('nan'):.4g}"
                        f", input finite {bool(torch.isfinite(i).all()) if i is not None else '?'}"
                    )

            return f

        hs = [mod.register_forward_hook(hk(nm)) for nm, mod in m.named_modules() if nm]
        keep = {nm: getattr(expert_modules_cache[nm], "_rec", None) for nm in expert_modules_cache}
        rd = rec_dense[0]
        for nm in expert_modules_cache:
            expert_modules_cache[nm]._rec = None
        rec_dense[0] = False
        try:
            with torch.no_grad():
                m(input_ids=x)
        finally:
            for h in hs:
                h.remove()
            for nm in expert_modules_cache:
                expert_modules_cache[nm]._rec = keep[nm]
            rec_dense[0] = rd
        print(f"hess_hf: non-finite at {found[0] if found else 'no module (only in the final odds)'}", flush=True)

    def ple_kw(x):
        """Qwen 4's n-gram (PLE) layer needs the token ids. Given only inputs_embeds, transformers finds them again by comparing every
        position with the whole token table (80 GB at 256 tokens), so they are passed along.
        """
        cfg = getattr(m.config, "text_config", None) or m.config
        return {"ple_input_ids": x} if getattr(cfg, "ple_layer_ids", None) else {}

    import inspect

    # without the backward pass nobody reads the odds, and on a small model they are a quarter of the work
    last_only = {"logits_to_keep": 1} if head not in names and "logits_to_keep" in inspect.signature(m.forward).parameters else {}

    def read_text(tag):
        torch.manual_seed(a.seed)  # every pass samples the same labels
        for c in range(n):
            if a.half and c % 2 != (a.half == "B"):
                continue  # the other half's chunk (sums are means over what was read)
            x = ids[c * a.ctx : (c + 1) * a.ctx][None].to(dev0)
            if a.no_out:
                with torch.no_grad():
                    m(input_ids=x, **last_only)
            else:
                # set before the forward: the experts pick their rows' types while it runs
                if tkind is not None:
                    kk = torch.zeros(a.ctx, dtype=torch.long)
                    sk = tkind[c * a.ctx + 1 : (c + 1) * a.ctx + 1]
                    kk[: len(sk)] = sk
                    if len(sk) < a.ctx and len(sk):
                        kk[len(sk) :] = sk[-1]
                    ROW_KIND[0] = kk
                e = emb(x).detach().requires_grad_(late is None)  # a leaf that needs grad, so the backward hooks fire
                if parts and first_pass[0]:
                    parts.on = True
                with off_card(m) if a.spare_card else contextlib.nullcontext():
                    logits = m(inputs_embeds=e, **ple_kw(x)).logits.float()
                if parts:
                    parts.on = False
                if not torch.isfinite(logits).all():
                    first = int((~torch.isfinite(logits)).any(-1)[0].nonzero()[0])
                    bad.append(c)
                    print(
                        f"hess_hf: {tag}: chunk {c + 1}: odds not finite from position {first} of {a.ctx}; chunk left out",
                        flush=True,
                    )
                    del logits, e
                    if len(bad) == 1:
                        diagnose(x)
                    if len(bad) > max(1, n // 4) * max(1, len(turns)):
                        raise SystemExit(f"hess_hf: {len(bad)} chunks with non-finite odds: too many to leave out")
                    continue
                with torch.no_grad():
                    y = torch.distributions.Categorical(logits=logits).sample()
                if wts is None:
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
                else:  # the odds at position p are for word p+1: its weight; sqrt, as H_out sums squared gradients
                    w = torch.ones(a.ctx)
                    seg = wts[c * a.ctx + 1 : (c + 1) * a.ctx + 1]
                    w[: len(seg)] = seg
                    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
                    loss = (ce * w.to(ce.device).sqrt()).sum()
                loss.backward()
                if parts and first_pass[0]:
                    parts.keep(x[0], e, logits[0], w if wts is not None else torch.ones(a.ctx))
                del loss, logits, e
            if cuda and c == 0:
                print(f"hess_hf: {tag}: most card memory in use {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            if a.try_card:
                card_proof()
            if c % 8 == 0 or c == n - 1:
                print(f"hess_hf: {tag}: chunk {c + 1}/{n} ({time.time() - t0:.0f} s)", flush=True)

    def probe(g):
        """One chunk forward and backward with nothing recorded and the first pass's expert sums already on the cards. If the cards
        run out of memory, the chunk is halved (the same number of tokens in all, down to 128) and tried again.
        """
        nonlocal n
        keep = {name: expert_modules_cache[name]._rec for name in g}
        rd = rec_dense[0]
        for name in g:
            expert_modules_cache[name]._rec = None
        rec_dense[0] = False
        total = n * a.ctx
        while True:
            for i in range(torch.cuda.device_count() if cuda else 0):
                torch.cuda.reset_peak_memory_stats(i)
            try:
                x = ids[: a.ctx][None].to(dev0)
                if a.no_out:
                    with torch.no_grad():
                        m(input_ids=x)
                else:
                    e = emb(x).detach().requires_grad_(late is None)
                    lg = m(inputs_embeds=e, **ple_kw(x)).logits.float()
                    if not torch.isfinite(lg).any():  # every odd is NaN: the weights did not load right
                        raise SystemExit(
                            "hess_hf: none of the model's next-word odds are finite on the first chunk: its weights did not load right"
                        )
                    lg.logsumexp(-1).sum().backward()
                    del lg, e
                peak = (
                    ", ".join(
                        f"cuda:{i} {torch.cuda.max_memory_allocated(i) / 2**30:.1f} of "
                        f"{torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GiB"
                        for i in range(torch.cuda.device_count() if cuda else 0)
                    )
                    or "no card"
                )
                tight = [
                    i
                    for i in range(torch.cuda.device_count() if cuda else 0)
                    if torch.cuda.max_memory_allocated(i) > 0.85 * torch.cuda.get_device_properties(i).total_memory
                ]
                if tight and a.ctx > 128:
                    raise torch.OutOfMemoryError(f"peak over 85% on cuda:{tight}")  # room for the sums' work
                print(f"hess_hf: chunks of {a.ctx} fit (peak {peak})", flush=True)
                break
            except torch.OutOfMemoryError:
                lg = e = None
                if cuda:
                    torch.cuda.empty_cache()
                if a.ctx <= 128:
                    raise SystemExit(
                        "hess_hf: out of card memory even at 128 tokens a chunk (use more cards or --expert-gb)"
                    )
                a.ctx //= 2
                n = min(total // a.ctx, len(ids) // a.ctx)
                # with very short chunks the statistics see only short contexts, so --min-ctx stops the run instead
                if a.ctx < a.min_ctx:
                    raise SystemExit(
                        f"hess_hf: chunks would fall to {a.ctx} tokens, under --min-ctx {a.min_ctx}: out of card memory (see the card split above)"
                    )
                print(f"hess_hf: out of card memory, chunks of {a.ctx} now ({n} of them, same tokens)", flush=True)
        for name in g:
            expert_modules_cache[name]._rec = keep[name]
        rec_dense[0] = rd
        if cuda:
            torch.cuda.empty_cache()

    def start_rec(name):
        mod = expert_modules_cache[name]
        E, I2, H = upw(mod).shape
        I = mod.down_proj.shape[2]
        dv = upw(mod).device
        z = lambda k: torch.zeros(E, k, k, device=dv)
        parts = [
            p for p in ("gate_up_proj", "down_proj") if p in exps[name]
        ]  # only the parts --only asks for: they can be 36 GB each
        mod._rec = {
            **{
                p: {"H_in": z(i), "H_out": None if a.no_out else z(o)}
                for p, i, o in (("gate_up_proj", H, I2), ("down_proj", I, H))
                if p in parts
            },
            "parts": parts,
            "n": torch.zeros(E, dtype=torch.float64),
            "n_out": torch.zeros(E, dtype=torch.float64),
            "out": not a.no_out,
            "hope": {
                **{k: torch.zeros(E, E, dtype=torch.float64, device=dv) for k in ("norm_prod_sums", "coselect_counts")},
                **{
                    k: torch.zeros(E, dtype=torch.float64, device=dv)
                    for k in ("gate_sums", "norm_sums", "norm_square_sums", "gate_norm_sums", "gate_norm_square_sums")
                },
                "total_tokens": 0,
            },
        }
        if N_KIND[0] and not a.no_out:
            mod._rec["kind"] = {
                "gate_up_proj": torch.zeros(E, N_KIND[0], dtype=torch.float64, device=dv),
                "down_proj": torch.zeros(E, N_KIND[0], dtype=torch.float64, device=dv),
            }

    def save_rec(name):
        mod = expert_modules_cache[name]
        rec = mod._rec
        nn_ = rec["n"].clamp(min=1).to(torch.float32)
        for part in ("gate_up_proj", "down_proj"):
            if part not in exps[name]:
                continue
            # stored as bfloat16: float32's range at half the disk space
            d = rec[part]
            out = {"H_in": (d["H_in"].cpu() / nn_[:, None, None]).bfloat16(), "n": rec["n"].clone()}
            if d["H_out"] is not None:
                out["H_out"] = (
                    d["H_out"].cpu() / rec["n_out"].clamp(min=1).to(torch.float32)[:, None, None]
                ).bfloat16()
            out["hope"] = {
                k: (v.cpu() if torch.is_tensor(v) else v) for k, v in rec["hope"].items()
            }  # HOPE's sums, the layer's
            if "kind" in rec:
                out["kind_cost"] = rec["kind"][part].cpu().float()
                out["kind_names"] = list(KIND_NAMES)
            dst = exps[name][part]
            if isinstance(dst, str):
                torch.save(out, os.path.join(a.out, dst + ".pt"))
                continue
            for (
                gname,
                r0,
                r1,
                order,
            ) in dst:  # split rows (gate_up_proj -> ffn_gate_exps + ffn_up_exps): H_out cut to the span
                o = dict(out)
                if "H_out" in o:
                    h = o["H_out"][:, r0:r1, r0:r1]
                    o["H_out"] = (h if order is None else h[:, order][:, :, order]).contiguous()
                dstp = os.path.join(a.out, gname + ".pt")
                if (
                    "H_out" not in o and gname != dst[0][0]
                ):  # the same sums as the part's first tensor: one copy on disk
                    if os.path.exists(dstp):
                        os.remove(dstp)
                    try:
                        os.link(os.path.join(a.out, dst[0][0] + ".pt"), dstp)
                        continue
                    except OSError:
                        pass  # a disk without links: a second copy
                torch.save(o, dstp)
        mod._rec = None
        del rec

    def flush_dense(prefix):
        """--by-layer: a finished layer's sums leave the card, in 16 bits as the experts' do"""
        for name in [k for k in acc if k.startswith(prefix) and acc[k] is not None and acc[k]["H_in"] is not None]:
            d = acc[name]
            if name in seg_hf or name not in names:
                d["H_in"] = d["H_in"].cpu()
                continue
            h = d["H_in"] / d["n"]
            idx = COL_PERM.get(name)
            if idx is not None:
                h = h[idx][:, idx]
            torch.save({"H_in": h.bfloat16().cpu().contiguous(), "n": rows_of(d)}, os.path.join(a.out, names[name] + ".pt"))
            acc[name] = None

    def save_linear(name):
        d = acc[name]
        if not d["n"]:
            raise SystemExit(f"hess_hf: nothing finite went into {names[name]}, so there are no numbers for it")
        out = {"H_in": (d["H_in"] / d["n"]).cpu(), "n": rows_of(d)}
        if name in COL_PERM:
            idx = COL_PERM[name]
            out["H_in"] = out["H_in"][idx][:, idx].contiguous()
        if d["H_out"] is not None:
            out["H_out"] = (d["H_out"] / max(d["n_out"], 1)).cpu()
        torch.save(out, os.path.join(a.out, names[name] + ".pt"))

    def settle():
        """after a pass: its sums leave the card. What is part of a fused tensor waits in ordinary memory for the rest of it"""
        for name in [k for k in acc if k in dense_now and acc[k] is not None]:
            if name in names:
                save_linear(name)
            if name not in seg_hf:
                acc[name] = None
                continue
            for side in ("H_in", "H_out"):
                if acc[name][side] is not None:
                    acc[name][side] = acc[name][side].cpu()

    # expert layers in groups that fit --expert-gb per card
    def need(name):
        mod = expert_modules_cache[name]
        E, I2, H = upw(mod).shape
        I = mod.down_proj.shape[2]
        return (
            4
            * E
            * sum(
                i * i + (0 if a.no_out else o * o)
                for p, i, o in (("gate_up_proj", H, I2), ("down_proj", I, H))
                if p in exps[name]
            )
            / 1e9
        )

    def cap(
        dev,
    ):  # --expert-gb, or (0) half of what the card has free once the model is on it (the rest: the backward pass)
        if a.expert_gb > 0:
            return a.expert_gb
        return 0.5 * torch.cuda.mem_get_info(dev)[0] / 1e9 if dev.type == "cuda" else float("inf")

    todo = list(exps)
    groups = []
    caps = {}
    while todo:
        used, g = {}, []
        for name in list(todo):
            dev = upw(expert_modules_cache[name]).device
            gb = need(name)
            if dev not in caps:
                caps[dev] = cap(dev)
            if g and used.get(dev, 0) + gb > caps[dev]:
                continue
            used[dev] = used.get(dev, 0) + gb
            g.append(name)
            todo.remove(name)
        groups.append(g)
    groups = groups or [[]]
    if a.group_names is not None:
        groups = [list(exps)]  # this process does one pass, chosen by the first process
    later = [] if a.same_process or a.group_names is not None else groups[1:]
    if later:
        groups = groups[:1]
    if a.by_layer:
        groups = later = []
        by_layer(
            m,
            ids[: n * a.ctx].reshape(n, a.ctx),
            a.by_layer,
            exps,
            start_rec,
            save_rec,
            acc,
            stop_after=2 if a.try_card else 0,
            flush=flush_dense,
            mapped=[*names, *seg_hf],
        )
    if not a.by_layer:
        print(
            f"hess_hf: experts read in {len(groups)} pass(es) of the text (room for expert sums: "
            f"{', '.join(f'{d} {c:.1f} GB' for d, c in caps.items())})",
            flush=True,
        )
    # the ordinary matrices' sums: all in the first pass if they fit in half of the card's free memory (a quarter beside experts, whose sums take
    # half), or the text is read again for the rest
    sums = {}
    for name, mod in m.named_modules():
        if name in names or name in seg_hf:
            o, i = mod.weight.shape
            sums[name] = (mod.weight.device, 4 * ((name not in seg_no_hin) * i * i + (not a.no_out and name != head) * o * o) / 1e9)
    room = {d: (0.25 if exps else 0.5) * torch.cuda.mem_get_info(d)[0] / 1e9 if d.type == "cuda" else float("inf") for d, _ in sums.values()}
    dense = in_passes(sums, room)
    if a.by_layer:
        dense_now.update(sums)
    elif len(dense) > 1:
        print(f"hess_hf: the other matrices' sums are {sum(gb for _, gb in sums.values()):.1f} GB, too much at once: {len(dense)} passes of the text for them", flush=True)
    turns = [(d, g) for d, g in itertools.zip_longest(dense, groups[:1], fillvalue=[])] + [([], g) for g in groups[1:]] if groups else []
    for gi, (now, g) in enumerate(turns):
        dense_now.clear()
        dense_now.update(now)
        for name in g:
            start_rec(name)
        if gi == 0:
            probe(g)
        rec_dense[0] = bool(now)
        read_text(f"pass {gi + 1}/{len(turns)}")
        first_pass[0] = False
        if parts and gi == 0:
            parts.save(a.parts, n * a.ctx)
        settle()
        for name in g:
            save_rec(name)
        if cuda:
            torch.cuda.empty_cache()
    for h in hooks:
        h.remove()
    if a.group_names is not None:
        print(
            f"hess_hf: pass of {len(exps)} expert blocks done, {len(bad)} chunks left out, {time.time() - t0:.0f} s",
            flush=True,
        )
        return
    for gname, segs in SEGS.items():  # fused or split linears: H_in of the shared input, H_out cut and joined by span
        ds = [acc[k] for k, *_ in segs]
        out = {"H_in": (ds[0]["H_in"] / ds[0]["n"]).cpu(), "n": rows_of(ds[0])}
        if segs[0][0] in COL_PERM:
            idx = COL_PERM[segs[0][0]]
            out["H_in"] = out["H_in"][idx][:, idx].contiguous()
        if all(d["H_out"] is not None for d in ds):
            cut = lambda h, r0, r1, o: h[r0:r1, r0:r1] if o is None else h[r0:r1, r0:r1][o][:, o]
            out["H_out"] = torch.block_diag(
                *[(cut(d["H_out"], r0, r1, o) / max(d["n_out"], 1)).cpu() for d, (_, r0, r1, o) in zip(ds, segs)]
            )
        torch.save(out, os.path.join(a.out, gname + ".pt"))
    for name, d in acc.items():
        if name in names and d is not None and a.by_layer:
            save_linear(name)
    if later:  # a second pass in the same process once gave non-finite odds at once, so later passes run in fresh ones
        del m, emb
        acc = dict.fromkeys(acc)
        expert_modules_cache.clear()
        gc.collect()  # the dense sums are saved
        if cuda:
            torch.cuda.empty_cache()
        for gi, g in enumerate(later, 2):
            print(f"hess_hf: pass {gi}/{len(later) + 1} in a fresh process ({len(g)} expert blocks)", flush=True)
            argv = [x for x in sys.argv[1:]]
            for flag in ("--ctx", "--chunks"):  # the chunk size the first pass settled on, and the same tokens
                if flag in argv:
                    i = argv.index(flag)
                    del argv[i : i + 2]
            r = subprocess.run(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    *argv,
                    "--ctx",
                    str(a.ctx),
                    "--chunks",
                    str(n),
                    "--group-names",
                    ",".join(g),
                ]
            )
            if r.returncode:
                raise SystemExit(f"hess_hf: pass {gi} stopped (exit {r.returncode})")
    json.dump(
        {
            "model": a.model,
            "chunks": n,
            "ctx": a.ctx,
            "half": a.half,
            "tensors": len(names) + len(SEGS),
            "expert_tensors": sum(1 if isinstance(g, str) else len(g) for v in exps.values() for g in v.values()),
            "passes": len(turns) + len(later) or 1,
            "chunks_left_out": len(bad),
            "seconds": round(time.time() - t0, 1),
            "out_factor": not a.no_out,
            "names": {
                **names,
                **{
                    f"{k}.{p}": (v if isinstance(v, str) else ",".join(x[0] for x in v))
                    for k, d in exps.items()
                    for p, v in d.items()
                },
                **{g: "+".join(f"{k}[{r0}:{r1}]" for k, r0, r1, _ in segs) for g, segs in SEGS.items()},
            },
        },
        open(os.path.join(a.out, "info.json"), "w"),
        indent=1,
    )
    print(
        f"hess_hf: {len(acc)} linears + {sum(1 if isinstance(g, str) else len(g) for v in exps.values() for g in v.values())} expert tensors, {n} chunks of {a.ctx}, "
        f"{len(turns) + len(later) or 1} pass(es), {time.time() - t0:.0f} s -> {a.out}"
    )


if __name__ == "__main__":
    main()
