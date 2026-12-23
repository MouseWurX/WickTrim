#!/usr/bin/env python3
"""The output side of the measuring step (the masked job Fisher, MJF) for NemoChonk's experts, in one read of the text.

  nemochonk_mjf.py --model DIR --text calib.txt --out mjf.gguf [--spans calib.spans.json] [--chunks 128 --ctx 2048] [--stop-at CLOCK]

For every expert weight it sums the squared gradient at each output row, on labels drawn from the model's own odds: the diagonal
of hess_hf.py's H_out. The whole H_out of the 28 "up" weights would be about 34 GB each and take a pass each. The labels, the
seed and the word weights (--spans) are the same as hess_hf.py's. It writes the format of llama-grad-stats, a tool of our engine
(WEIGHT.out_sum2 [experts, rows] and WEIGHT.counts); the input side, and the step that joins
the two, belong to this model's runs and will come here with them.

Measured once on the real weights: 192 pieces of 2048 words in 616 s on one H200, 98.9 GB at the peak. No other card was tried."""

import argparse, json, os, time

import torch
import torch.nn.functional as F

import nemochonk as NC


class Sums:
    """one expert layer's squared output gradients, by expert and row"""

    def __init__(self, ex):
        E, dev = ex.num_experts, ex.up_proj.device
        self.part = {}
        for name in ("up", "down"):
            self.part[name] = (
                torch.zeros(E, getattr(ex, name + "_proj").shape[1], device=dev, dtype=torch.float64),
                torch.zeros(E, device=dev, dtype=torch.float64),
            )

    def __call__(self, up, down, expert):
        for (total, count), v in ((self.part["up"], up), (self.part["down"], down)):
            if v.requires_grad:
                v.register_hook(lambda g, total=total, count=count: self.add(total, count, g, expert))

    @staticmethod
    def add(total, count, g, expert):
        total.index_add_(0, expert, g.detach().float().square().to(total.dtype))
        count.index_add_(0, expert, torch.ones_like(expert, dtype=count.dtype))


def main():
    ap = argparse.ArgumentParser()
    for x in ("model", "text", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--spans")
    ap.add_argument("--chunks", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--stop-at", type=float, default=0, help="a clock time (seconds since 1970): stop before the chunk that would pass it and save what was read"
    )
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoTokenizer

    if not os.path.exists(os.path.join(a.model, "config.json")):
        NC.config(json.load(open(os.path.join(a.model, "params.json")))).save_pretrained(a.model)
    m = NC.load(a.model, dev)
    [p.requires_grad_(False) for p in m.parameters()]
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = tok(open(a.text, encoding="utf-8").read(), return_offsets_mapping=bool(a.spans))
    ids = torch.tensor(enc["input_ids"])
    wts = None
    if a.spans:
        import wick_mask

        wts = torch.tensor(wick_mask.token_weights(enc["offset_mapping"], [tuple(x) for x in json.load(open(a.spans))["spans"]]), dtype=torch.float32)
        print(f"mjf: {float((wts > 0).float().mean()) * 100:.1f}% of the words count", flush=True)
    n = min(a.chunks, len(ids) // a.ctx)
    if n < 1:
        raise SystemExit(f"mjf: the text has {len(ids)} tokens, less than one chunk of {a.ctx}")
    sums = {}
    for i, l in enumerate(m.model.layers):
        if hasattr(l.mlp, "experts"):
            sums[i] = l.mlp.experts.tap = Sums(l.mlp.experts)
    first = min(sums)
    m.model.layers[first].register_forward_pre_hook(lambda mod, args: (args[0].detach().requires_grad_(True), *args[1:]))
    torch.manual_seed(a.seed)
    t0 = time.time()
    bad = 0
    done = 0
    for c in range(n):
        if a.stop_at and done and time.time() + 1.5 * (time.time() - t0) / done > a.stop_at:
            print(f"mjf: out of time, stopping after {done} of {n} chunks", flush=True)
            break
        done = c + 1
        x = ids[c * a.ctx : (c + 1) * a.ctx][None].to(dev)
        logits = m(input_ids=x, use_cache=False).logits.float()
        if not torch.isfinite(logits).all():
            bad += 1
            print(f"mjf: chunk {c + 1}: odds not finite, left out", flush=True)
            if bad > max(1, n // 16):
                raise SystemExit(f"mjf: {bad} chunks with odds that are not finite")
            continue
        with torch.no_grad():
            y = torch.distributions.Categorical(logits=logits).sample()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        w = torch.ones(a.ctx)
        if wts is not None:
            seg = wts[c * a.ctx + 1 : (c + 1) * a.ctx + 1]
            w[: len(seg)] = seg  # position p predicts word p + 1
        (ce * w.to(dev).sqrt()).sum().backward()
        del logits, ce
        if c in (0, 1) or c % 16 == 15 or c == n - 1:
            print(
                f"mjf: chunk {c + 1}/{n} ({time.time() - t0:.0f} s)" + (f", peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if dev == "cuda" else ""),
                flush=True,
            )
    import gguf

    out = gguf.GGUFWriter(a.out + ".part", "grad-stats")
    out.add_uint32("mjf.chunks", done - bad)
    out.add_uint32("mjf.ctx", a.ctx)
    for i, s in sums.items():
        for part, (total, count) in s.part.items():
            if not torch.isfinite(total).all() or not float(total.sum()) > 0:
                raise SystemExit(f"mjf: layer {i} {part}: no usable gradient")
            name = f"blk.{i}.ffn_{part}_exps.weight"
            out.add_tensor(name + ".out_sum2", total.float().cpu().numpy())
            out.add_tensor(name + ".counts", count.float().cpu().numpy())
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    os.replace(a.out + ".part", a.out)
    print(
        f"mjf: {len(sums)} expert layers, {done - bad} chunks of {a.ctx}, {time.time() - t0:.0f} s -> {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
