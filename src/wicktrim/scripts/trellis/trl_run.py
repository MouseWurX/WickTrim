#!/usr/bin/env python3
"""Trellis-code the linears of a GGUF with LDLQ or YAQA (trl_quant.py), on one or several cards, into codes/ for trl_write.py.

  trl_run.py --weights src.gguf --hess hess/ --out codes/ --bits 2 --mode ldlq|yaqa [--match REGEX] [--devices 2] [--plan bits.tsv]
  trl_run.py --weights cut-q8.gguf --x x_dump/ --out codes/ --bits 2 --mode ldlq --match ffn_down_exps   (experts, H_in only)

The weights come from a BF16/F16/F32 GGUF (the converted full-size brain, same names as the file trl_write.py patches).
MoE experts (3D) take each expert's own factors from hess_hf.py (LDLQ or YAQA), or H_in from x_dump (LDLQ). --plan gives
some tensors their own width (bits by part, trl_parts.py). --devices N starts one worker per card; the tensors are dealt
out largest first to the least loaded card, so the cards finish together. A restart skips tensors whose .npz is there.
report.tsv per tensor: name, shape, mode, bits, layer loss (relative, on H_in), drift (the Kronecker estimate of the KL
per word it adds, 1/2 n tr(H_out dW H_in dW^T) / words read; nan without H_out), seconds, card, bytes in the file.
28 Nov 2026 (thread "Shrink Flash-Next with GPTQ and trellis")."""
import argparse, glob, os, re, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


_READERS = {}


def load_weight(reader_path, name):
    """one tensor as float32; the GGUF is opened once per worker: opening one with a 151k-word vocabulary takes ~5 s
    (gguf-py parses every token string), which was most of the canaries' trellis time (28 Nov, card near 50 W)"""
    import gguf
    from gguf.quants import dequantize
    if reader_path not in _READERS:
        r = gguf.GGUFReader(reader_path); _READERS[reader_path] = (r, {t.name: t for t in r.tensors})
    t = _READERS[reader_path][1][name]
    ne = [int(x) for x in t.shape]  # [K, N] or [K, N, E] (experts)
    while len(ne) > 2 and ne[-1] == 1: ne.pop()  # newer llama-quantize writes four sizes for every tensor
    w = np.array(dequantize(t.data, t.tensor_type), dtype=np.float32)
    return torch.from_numpy(w.reshape(ne[2], ne[1], ne[0]) if len(ne) == 3 else w.reshape(ne[1], ne[0]))


class DiagH:
    """[E, N] diagonals that give one expert's [N, N] H_out at a time: a full [E, N, N] for 512 experts 4096 wide would
    be ~34 GB a tensor"""
    def __init__(self, d): self.d = d
    def __getitem__(self, e): return torch.diag(self.d[e])


def expert_hessians(a, name, K, N, E):
    """per expert (H_in, H_out or None, rows): from hess_hf.py's file, else x_dump's records (H_in only, as
    pod/gsq/gsq_q2.py). An expert with fewer than --min-rows rows takes the row-weighted mean of all experts' factors."""
    p = os.path.join(a.hess, name + ".pt") if a.hess else None
    if p and os.path.exists(p):
        h = torch.load(p); n = h["n"].double(); Hi = h["H_in"].float(); Ho = h.get("H_out")
        w = (n / n.sum().clamp(min=1)).float()
        pool_i = torch.einsum("e,eij->ij", w, Hi); few = n < a.min_rows
        Hi[few] = pool_i
        if Ho is not None:
            Ho = Ho.float(); Ho[few] = torch.einsum("e,eij->ij", w, Ho)
        elif h.get("H_out_diag") is not None:  # Dec 21 (x_to_hess.py --grads, Lamplight grad-stats): a diagonal per expert
            d = h["H_out_diag"].float(); d[few] = torch.einsum("e,ei->i", w, d); Ho = DiagH(d)
        if few.any(): print(f"trl_run: {name}: {int(few.sum())} of {E} experts had under {a.min_rows} rows, they take the pooled factors", flush=True)
        return Hi, Ho, n.tolist()
    sys.path.insert(0, os.path.join(HERE, "..", "gsq")); import gsq_q2
    xs = gsq_q2.load_x(os.path.join(a.x, name + ".x"), K, E)
    H, share = gsq_q2.hessians(xs, E, K, "cpu", 0.0, a.min_rows)
    return H, None, [0] * E


def measure2(a, j, name, shape, k, res, Ws, His, Hos2, ns, E, dev, rep2, sample=None):
    """--hess2 (WickTrim, 30 Nov): the same codes' drift again against another Hessian set's H_out (hess_hf.py --spans),
    in that set's own scale (its words read), into --out2's report.tsv and experts.tsv, for wick_plan.py. LDLQ rounding
    reads only H_in, so one ladder serves both; compare the two drifts by rank only. j: which --hess2 set (6 Dec: a
    comma list, e.g. the masked Hessians of two disjoint halves for plan_stability.py)."""
    kron, per = 0.0, []
    for r, W, hi, ho, n in zip(res, Ws, His, Hos2, ns):
        if ho is None: continue
        D = r["W_hat"] - W.to(r["W_hat"].device).double(); Hd = hi.to(D.device).double()
        ke = 0.5 * float(n) * float(torch.trace(ho.to(D.device).double() @ D @ Hd @ D.T)) / a.tokens2[j]; kron += ke; per.append((float(n), ke))
    if not per: kron = float("nan")
    if sample is not None: kron *= sample / max(sum(ns), 1e-30)
    elif E and len(per) == E:
        with open(os.path.join(a.out2[j], f"experts-{dev.replace(':', '')}.tsv"), "a") as f:
            for e, (n_e, ke) in enumerate(per): f.write(f"{name}\t{e}\t{n_e:.0f}\t{ke:.6g}\n")
    nbytes = max(E, 1) * (Ws[0].shape[0] * Ws[0].shape[1] * k // 8 + Ws[0].shape[1] // 16 * 2 + Ws[0].shape[1] * 4 + Ws[0].shape[0] * 4)
    rep2.write(f"{name}\t{shape}\t{a.mode}-hess2\t{k}\tnan\t{kron:.6g}\t0\t{dev}\t{nbytes}\n"); rep2.flush()


def finish(a, name, shape, k, res, Ws, His, Hos, ns, E, N, K, t0, dev, rep, sample=None, Hos2=None, rep2=None):
    """measure and save one tensor from its coded parts (res: one dict per coded matrix, experts in order)"""
    import trl_codec as C
    if rep2 is not None:
        for j, (h2, r2) in enumerate(zip(Hos2, rep2)): measure2(a, j, name, shape, k, res, Ws, His, h2, ns, E, dev, r2, sample)
    lin, kron, n_used, per = 0.0, 0.0, 0.0, []
    for r, W, hi, ho, n in zip(res, Ws, His, Hos, ns):
        D = r["W_hat"] - W.to(r["W_hat"].device).double(); Hd = hi.to(D.device).double(); Wd = W.to(D.device).double()
        if ho is not None: ho = ho.to(D.device)
        lin += float(torch.trace(D @ Hd @ D.T)) / max(float(torch.trace(Wd @ Hd @ Wd.T)), 1e-30) / len(res)
        if ho is not None:
            ke = 0.5 * float(n) * float(torch.trace(ho.double() @ D @ Hd @ D.T)) / a.tokens; kron += ke; per.append((float(n), ke))
        elif a.drift_in:  # Dec 21 (no H_out, e.g. x_dump): the output's squared error a word, weighted by the rows routed
            ke = 0.5 * float(n) * float(torch.trace(D @ Hd @ D.T)) / a.tokens; kron += ke; per.append((float(n), ke))
        n_used += float(n)
    if E and sample is None and len(per) == E:  # each expert's own drift, for WickTrim's plan (wick_plan.py)
        with open(os.path.join(a.out, f"experts-{dev.replace(':', '')}.tsv"), "a") as f:
            for e, (n_e, ke) in enumerate(per): f.write(f"{name}\t{e}\t{n_e:.0f}\t{ke:.6g}\n")
    if not any(h is not None for h in Hos) and not a.drift_in: kron = float("nan")
    if sample is not None:  # experts priced from a sample: drift scaled up by the rows routed to all of them
        kron *= sample / max(n_used, 1e-30)
    else:
        words = np.concatenate([C.tiles_to_words(r["states"], k) for r in res])
        extra = dict(E=E, s16=np.stack([r["s16"] for r in res]), pre=np.stack([r["pre"] for r in res]), post=np.stack([r["post"] for r in res])) if E \
            else dict(s16=res[0]["s16"], pre=res[0]["pre"], post=res[0]["post"])
        np.savez(os.path.join(a.out, name + ".npz.part"), words=words, k=k, K=K, N=N, desc=np.array(res[0]["desc"], np.int32), **extra)
        os.replace(os.path.join(a.out, name + ".npz.part.npz"), os.path.join(a.out, name + ".npz"))
    nbytes = max(E, 1) * (N * K * k // 8 + K // 16 * 2 + K * 4 + N * 4)
    tag = a.mode + (f"-sample{len(res)}" if sample is not None else "")
    rep.write(f"{name}\t{shape}\t{tag}\t{k}\t{lin:.6g}\t{kron:.6g}\t{time.time() - t0:.1f}\t{dev}\t{nbytes}\n"); rep.flush()
    print(f"trl_run[{dev}]: {name} {shape} {tag} {k} bits, layer loss {lin:.4g}, drift {kron:.4g}, {time.time() - t0:.1f} s", flush=True)


def work(rank, dev, jobs, a):
    """codes this card's tensors; many coded matrices share each card call (trl_quant.quantize_many): every expert of a
    tensor, or several dense tensors at once, until a step holds about --tiles tiles"""
    import trl_quant as Q
    if dev.startswith("cuda"): torch.cuda.set_device(dev)
    torch.set_num_threads(max(1, os.cpu_count() // max(1, a.devices)))
    rep = open(os.path.join(a.out, f"report-{rank}.tsv"), "a")
    rep2 = [open(os.path.join(o, f"report-{rank}.tsv"), "a") for o in a.out2] if a.hess2 else None
    def ho2(name, E):  # each other set's H_out (experts: per expert, the same pooling of rarely picked ones)
        if not a.hess2: return None
        out = []
        for h2 in a.hess2:
            p = os.path.join(h2, name + ".pt")
            if not os.path.exists(p):
                if a.hess2_partial: out.append(None); continue  # that set skipped this tensor: its drift row is nan
                raise SystemExit(f"trl_run: --hess2 has no {p}")
            if not E: out.append(torch.load(p).get("H_out")); continue
            b = a.hess; a.hess = h2
            try: out.append(expert_hessians(a, name, 0, 0, E)[1])
            finally: a.hess = b
        return out
    yq = a.mode == "yaqa"
    dense = []  # (name, k, W, H_in, H_out, n, H_out of --hess2) waiting for a shared run
    tm = {"load": 0.0, "code": 0.0}; t_all = time.time()
    def flush():
        if not dense: return
        t0 = time.time()
        for k in sorted({d[1] for d in dense}):
            grp = [d for d in dense if d[1] == k]
            res = Q.quantize_many([Q._job(d[2], k, d[3], d[4] if yq else None, seed=a.seed, damp_out=a.damp_out) for d in grp], k)
            for d, r in zip(grp, res):
                N, K = d[2].shape
                finish(a, d[0], f"{N}x{K}", k, [r], [d[2]], [d[3]], [d[4]], [d[5]], 0, N, K, t0, dev, rep, Hos2=[[x] for x in d[6]] if d[6] is not None else None, rep2=rep2)
        dense.clear(); tm["code"] += time.time() - t0
        if dev.startswith("cuda"): torch.cuda.empty_cache()
    for name in jobs:
        t0 = time.time()
        W = load_weight(a.weights, name).to(dev); tm["load"] += time.time() - t0
        k = a.plan.get(name, a.bits)
        if W.dim() == 3:  # experts: one coded matrix each, same sides and desc, H per expert (hess_hf.py, or x_dump: H_in only)
            flush()
            E, N, K = W.shape
            Hi, Ho, n_e = expert_hessians(a, name, K, N, E); Ho2 = ho2(name, E)
            if yq and Ho is None: raise SystemExit(f"trl_run: {name}: YAQA needs the experts' H_out (hess_hf.py without --no-out)")
            tc = time.time(); pick = list(range(E))
            if a.sample and a.sample < E:  # price the width from a few experts (the busiest and an even spread)
                order = sorted(range(E), key=lambda e: -n_e[e]); pick = sorted(set(order[:a.sample // 2] + order[::max(1, E // (a.sample - a.sample // 2))]))[:a.sample]
            per = max(1, a.tiles // (N // 16)); res = []
            for i in range(0, len(pick), per):
                es = pick[i:i + per]
                res += Q.quantize_many([Q._job(W[e], k, Hi[e].to(dev), Ho[e].to(dev) if yq else None, seed=a.seed + e, damp_out=a.damp_out) for e in es], k)
            finish(a, name, f"{E}x{N}x{K}", k, res, [W[e] for e in pick], [Hi[e] for e in pick],
                   [Ho[e] if Ho is not None else None for e in pick], [n_e[e] for e in pick], E, N, K, t0, dev, rep,
                   sample=sum(n_e) if len(pick) < E else None, Hos2=[[H[e] if H is not None else None for e in pick] for H in Ho2] if a.hess2 else None, rep2=rep2)
            tm["code"] += time.time() - tc; del W, Hi, Ho
            if dev.startswith("cuda"): torch.cuda.empty_cache()
        else:
            tl = time.time(); h = torch.load(os.path.join(a.hess, name + ".pt")); tm["load"] += time.time() - tl
            Ho = h.get("H_out")
            if yq and Ho is None: raise SystemExit(f"trl_run: {name} has no H_out (hess_hf.py ran with --no-out)")
            dense.append((name, k, W, h["H_in"].to(dev), Ho.to(dev) if Ho is not None else None, h["n"], ho2(name, 0)))
            if sum(d[2].shape[0] // 16 for d in dense) >= a.tiles: flush()
    flush()
    print(f"trl_run[{dev}]: {len(jobs)} tensors in {time.time() - t_all:.0f} s: loading {tm['load']:.0f} s, coding and saving "
          f"{tm['code']:.0f} s (the seconds column counts each tensor's whole shared batch)", flush=True)
    if Q.DAMP_RAISED[0]: print(f"trl_run[{dev}]: {Q.DAMP_RAISED[0]} Hessians needed more damping to factor (rarely picked experts)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--hess", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, required=True); ap.add_argument("--mode", choices=["ldlq", "yaqa"], required=True)
    ap.add_argument("--match", default=r"^blk\.\d+\.(attn_(q|k|v|output)|ffn_(gate|up|down))\.weight$")
    ap.add_argument("--devices", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--x", default=None, help="x_dump folder: per-expert inputs for MoE expert tensors (3D)")
    ap.add_argument("--min-rows", type=int, default=128)
    ap.add_argument("--tiles", type=int, default=8192, help="tiles a card call aims for (more matrices coded at once)")
    ap.add_argument("--sample", type=int, default=0, help="experts: code only this many per tensor to price a width (no codes saved)")
    ap.add_argument("--damp-out", type=float, default=0.01, help="YAQA: H_out + this x mean(diag) I (more = trust the output side less)")
    ap.add_argument("--hess2", default=None, help="WickTrim: also measure each code's drift against this Hessian set's H_out (hess_hf.py --spans); a comma list for several")
    ap.add_argument("--out2", default=None, help="with --hess2: where that drift goes (report.tsv, experts.tsv; no codes); a comma list, one per --hess2")
    ap.add_argument("--hess2-partial", action="store_true", help="a --hess2 set may lack some tensors (e.g. made for a narrower coded set): their rows say nan")
    ap.add_argument("--drift-in", action="store_true", help="where there is no H_out (x_dump, LDLQ): drift = 0.5 n tr(D H_in D^T) / tokens, the output's squared error on the input side only (Dec 21, Mistral 5 Nano); one unit for every coded tensor of a run, never mixed with YAQA drift")
    ap.add_argument("--plan", default=None, help="tsv of tensor name and bits (trl_parts.py); others take --bits")
    a = ap.parse_args()
    a.plan = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(a.plan) if l.strip() and not l.startswith("#")} if a.plan else {}
    info = os.path.join(a.hess, "info.json") if a.hess else None
    a.tokens = (lambda d: d["chunks"] * d["ctx"])(__import__("json").load(open(info))) if info and os.path.exists(info) else 1
    if bool(a.hess2) != bool(a.out2): raise SystemExit("trl_run: --hess2 and --out2 go together")
    a.hess2 = [x for x in a.hess2.split(",") if x] if a.hess2 else []; a.out2 = [x for x in a.out2.split(",") if x] if a.out2 else []
    if len(a.hess2) != len(a.out2): raise SystemExit("trl_run: one --out2 for each --hess2")
    def tokens_of(h):  # tokens read (a half reads every second chunk: hess_hf.py --half)
        p = os.path.join(h, "info.json")
        if not os.path.exists(p): return 1
        d = __import__("json").load(open(p)); return d["chunks"] * d["ctx"] // (2 if d.get("half") else 1)
    a.tokens2 = [tokens_of(h) for h in a.hess2]
    import gguf
    os.makedirs(a.out, exist_ok=True)
    for o in a.out2: os.makedirs(o, exist_ok=True)
    r = gguf.GGUFReader(a.weights)
    # with --hess2, a tensor is done only when its second drift is there too (a restart codes it again otherwise)
    done2 = None
    if a.out2:
        sets = []
        for o in a.out2:
            s2 = set()
            for p in [os.path.join(o, "report.tsv")] + glob.glob(os.path.join(o, "report-*.tsv")):
                if os.path.exists(p): s2 |= {l.split("\t")[0] for l in open(p) if l.strip()}
            sets.append(s2)
        done2 = set.intersection(*sets)
    done2 = done2 if done2 is not None else type("All", (), {"__contains__": lambda self, x: True})()
    todo = [(t.name, int(np.prod([int(x) for x in t.shape]))) for t in r.tensors if re.search(a.match, t.name) and sum(int(x) > 1 for x in t.shape) in (2, 3)
            and not (os.path.exists(os.path.join(a.out, t.name + ".npz")) and t.name in done2)]
    exp = {t.name for t in r.tensors if sum(int(x) > 1 for x in t.shape) == 3}
    bad = [n for n, _ in todo if (n in exp and not (a.x and os.path.exists(os.path.join(a.x, n + ".x")))
                                  and not (a.hess and os.path.exists(os.path.join(a.hess, n + ".pt"))))
           or (n not in exp and not (a.hess and os.path.exists(os.path.join(a.hess, n + ".pt"))))]
    if bad: raise SystemExit(f"trl_run: no Hessian (--hess, or --x for experts) for {len(bad)} tensor(s), e.g. {bad[:2]}")
    del r
    cards = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(min(a.devices, cards))] or ["cpu"] * a.devices
    load = [0] * len(devs); share = [[] for _ in devs]
    for n, sz in sorted(todo, key=lambda x: -x[1]):
        i = load.index(min(load)); share[i].append(n); load[i] += sz
    print(f"trl_run: {len(todo)} tensors over {len(devs)} worker(s) {devs}", flush=True)
    if len(devs) == 1: work(0, devs[0], share[0], a)
    else:
        import torch.multiprocessing as mp
        ps = [mp.get_context("spawn").Process(target=work, args=(i, devs[i], share[i], a)) for i in range(len(devs))]
        [p.start() for p in ps]; [p.join() for p in ps]
        if any(p.exitcode for p in ps): raise SystemExit("trl_run: a worker failed")
    with open(os.path.join(a.out, "report.tsv"), "a") as f:
        for p in sorted(glob.glob(os.path.join(a.out, "report-*.tsv"))):  # every worker's, also one from a stopped run on more cards
            f.write(open(p).read()); os.remove(p)
    for o in [a.out] + list(a.out2):
        if o != a.out:
            with open(os.path.join(o, "report.tsv"), "a") as f:
                for p in sorted(glob.glob(os.path.join(o, "report-*.tsv"))): f.write(open(p).read()); os.remove(p)
        with open(os.path.join(o, "experts.tsv"), "a") as f:  # per-expert drift (WickTrim), joined the same way
            for p in sorted(glob.glob(os.path.join(o, "experts-*.tsv"))):
                f.write(open(p).read()); os.remove(p)


if __name__ == "__main__":
    main()
