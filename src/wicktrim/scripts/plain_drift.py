#!/usr/bin/env python3
r"""Price every weight at every type: how much would it change the model's next-word odds?

  plain_drift.py --ref ref-bf16.gguf --hess hess/ --type types/IQ3_XXS.gguf --type types/Q5_K.gguf ... \
                 --match '^blk\.(0|1)\.(attn_q|ffn_down)\.weight$' --out prices.tsv [--devices 4]

Each --type file is the whole model written by llama-quantize with the same importance matrix and every planned weight at
one type. So the weights priced here are the weights that ship. Where a type doesn't fit a weight's rows, llama-quantize's
own fallback is priced under its real name. For every weight and every type:

  drift = 1/2 n tr(H_out D H_in D^T) / words read,   D = the written weight - the full weight

This is YAQA's two-sided (Kronecker) estimate of the added KL divergence per word (Tseng et al., arXiv 2505.22988), with
H_in and H_out from hess_hf.py. drift_one() is the formula. Each expert is priced with its own statistics, and the prices
are summed; experts that were rarely picked share the average (expert_stats.py).

Writes rows: name, type, bytes (the weight's real size in that file), drift. plain_plan.py picks one type per weight from
them. The idea of types per tensor under an exact budget follows RCO (ISTA DASLab: Helcig and Alistarh, arXiv 2605.00649).

The prices are estimates. On some models they rank layers wrongly, so plain_probe.py checks them against real measurements.
"""

import argparse, json, os, re, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from expert_stats import expert_hessians  # noqa: E402

_R = {}


def tensor(path, name):
    """(float32 weight [E,N,K] or [N,K], type name, bytes) from a GGUF, the file opened once per worker"""
    import gguf
    from gguf.quants import dequantize

    if path not in _R:
        r = gguf.GGUFReader(path)
        _R[path] = {t.name: t for t in r.tensors}
    t = _R[path][name]
    ne = [int(x) for x in t.shape]
    while len(ne) > 2 and ne[-1] == 1:
        ne.pop()  # newer llama-quantize writes four sizes for every tensor
    w = np.array(dequantize(t.data, t.tensor_type), dtype=np.float32)
    w = w.reshape(ne[2], ne[1], ne[0]) if len(ne) == 3 else w.reshape(ne[1], ne[0])
    return torch.from_numpy(w), t.tensor_type.name, int(t.n_bytes)


def drift_one(W, Q, Hi, Ho, n, tokens, dev):
    """1/2 n tr(H_out D H_in D^T) / tokens; without H_out, the input side only (the output's squared error)"""
    D = Q.to(dev).double() - W.to(dev).double()
    DH = D @ Hi.to(dev).double()
    if Ho is None:
        return 0.5 * float(n) * float((DH * D).sum()) / tokens
    return 0.5 * float(n) * float(((Ho.to(dev).double() @ D) * DH).sum()) / tokens


KEPT = "Q8_0"


def split_todo(todo, hess, must, out_factor, first_type, log=print):
    """(weights to measure, rows for the ones that stay at 8 bits). Every weight in the layers is on the list, so nothing is
    squeezed without a price. A weight with no statistics (no gradient reaches it) stops the run if --must names it, and
    otherwise goes into the plan at 8 bits. One that llama-quantize leaves alone (a router) goes in as it is, so the plan's
    bytes are the file's.
    """
    import gguf

    go, rows, gone = [], [], []
    for name, sz in todo:
        p = os.path.join(hess, name + ".pt")
        have = os.path.exists(p)
        if re.search(must, name):
            if not have:
                gone.append(name)
            else:
                go.append((name, sz))
            continue
        if have and out_factor:
            have = torch.load(p, mmap=True).get("H_out") is not None
        if have:
            go.append((name, sz))
            continue
        t = first_type[name]
        if t.tensor_type.name in ("F64", "F32", "F16", "BF16"):
            rows.append(f"{name}\t{t.tensor_type.name}\t{int(t.n_bytes)}\t0\n")
            continue
        ne = [int(x) for x in t.shape]
        ok = ne[0] % 32 == 0
        ty = gguf.GGMLQuantizationType[KEPT if ok else "BF16"]
        bs, ts = gguf.GGML_QUANT_SIZES[ty]
        rows.append(f"{name}\t{ty.name}\t{int(np.prod(ne)) // bs * ts}\t0\n")
    if gone:
        raise SystemExit(f"plain_drift: no Hessian for {len(gone)} tensor(s), e.g. {gone[:2]}")
    if rows:
        log(
            f"plain_drift: {len(rows)} tensor(s) have no gradient to price them and stay at 8 bits or more: "
            + ", ".join(sorted({re.sub(r"^blk\.\d+\.", "", r.split(chr(9))[0]) for r in rows})),
            flush=True,
        )
    return go, rows


def work(rank, dev, jobs, a, out_path):
    if dev.startswith("cuda"):
        torch.cuda.set_device(dev)
    torch.set_num_threads(max(1, os.cpu_count() // max(1, a.workers or a.devices)))
    with open(out_path, "a") as f:
        for name in jobs:
            t0 = time.time()
            W, _, _ = tensor(a.ref, name)
            if W.dim() == 3:
                E, N, K = W.shape
                Hi, Ho, ns = expert_hessians(a, name, K, N, E)
            else:
                h = torch.load(os.path.join(a.hess, name + ".pt"))
                Hi, Ho, ns = h["H_in"].float(), h.get("H_out"), float(h["n"])
                if Ho is not None:
                    Ho = Ho.float()
            for tf in a.type:
                Q, tname, nb = tensor(tf, name)
                if tuple(Q.shape) != tuple(W.shape):
                    raise SystemExit(
                        f"plain_drift: {name} is {tuple(Q.shape)} in {tf}, {tuple(W.shape)} in the reference"
                    )
                if W.dim() == 3:
                    d = sum(
                        drift_one(W[e], Q[e], Hi[e], Ho[e] if Ho is not None else None, ns[e], a.tokens, dev)
                        for e in range(W.shape[0])
                        if ns[e] > 0
                    )
                else:
                    d = drift_one(W, Q, Hi, Ho, ns, a.tokens, dev)
                f.write(f"{name}\t{tname}\t{nb}\t{d:.6g}\n")
                f.flush()
                del Q
            print(f"plain_drift[{rank}:{dev}]: {name} at {len(a.type)} types, {time.time() - t0:.1f} s", flush=True)
            del W
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="the BF16 GGUF (the weights every type is measured against)")
    ap.add_argument(
        "--hess", required=True, help="hess_hf.py's folder for these tensors (H_in, H_out per tensor or expert)"
    )
    ap.add_argument(
        "--type", action="append", required=True, help="a GGUF with every coded tensor at one type (repeat)"
    )
    ap.add_argument("--match", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--min-rows", type=int, default=128)
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help="workers (default one a card); more share the cards, since "
        "reading the I-quant files back on the processor is the slow part (~50M weights a second a worker)",
    )
    ap.add_argument(
        "--must",
        default=".",
        help="a tensor matching this without a Hessian stops the run (default: every one); others stay at 8 bits",
    )
    a = ap.parse_args()
    a.x = None
    info = os.path.join(a.hess, "info.json")
    info = json.load(open(info)) if os.path.exists(info) else {}
    a.tokens = info["chunks"] * info["ctx"] if info else 1
    import gguf

    r = gguf.GGUFReader(a.ref)
    m = re.compile(a.match)
    done = {l.split("\t")[0] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [
        (t.name, int(np.prod([int(x) for x in t.shape])))
        for t in r.tensors
        if m.search(t.name) and sum(int(x) > 1 for x in t.shape) in (2, 3) and t.name not in done
    ]
    todo, kept = split_todo(
        todo, a.hess, a.must, info.get("out_factor", False), {t.name: t for t in gguf.GGUFReader(a.type[0]).tensors}
    )
    if kept:
        with open(a.out, "a") as f:
            f.write("".join(kept))
    del r
    cards = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nc = min(a.devices, cards)
    devs = [f"cuda:{i % nc}" for i in range(max(a.workers, nc))] if nc else ["cpu"] * max(1, a.workers)
    load = [0] * len(devs)
    share = [[] for _ in devs]
    for n, sz in sorted(todo, key=lambda x: -x[1]):
        i = load.index(min(load))
        share[i].append(n)
        load[i] += sz
    print(f"plain_drift: {len(todo)} tensors x {len(a.type)} types over {devs}", flush=True)
    parts = [a.out + f".part{i}" for i in range(len(devs))]
    if len(devs) == 1:
        work(0, devs[0], share[0], a, parts[0])
    else:
        import torch.multiprocessing as mp

        ps = [
            mp.get_context("spawn").Process(target=work, args=(i, devs[i], share[i], a, parts[i]))
            for i in range(len(devs))
        ]
        [p.start() for p in ps]
        [p.join() for p in ps]
        if any(p.exitcode for p in ps):
            raise SystemExit("plain_drift: a worker failed")
    with open(
        a.out, "a"
    ) as f:  # a tensor counts as done only with every type's row (a stopped worker's half rows are dropped)
        for p in parts:
            if not os.path.exists(p):
                continue
            rows = [l for l in open(p) if l.strip()]
            by = {}
            for l in rows:
                by.setdefault(l.split("\t")[0], []).append(l)
            for n, ls in by.items():
                if len(ls) >= len(a.type):
                    f.write("".join(ls[: len(a.type)]))
            os.remove(p)


if __name__ == "__main__":
    main()
