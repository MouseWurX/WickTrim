#!/usr/bin/env python3
"""nemopart.py: NemoChonk's experts one layer at a time, so the processors can write files while the card still reads the next layer.
  list REF                                 expert layers the brain runs (the MTP layer is left out)
  text CALIB BOB_APP OUT CHUNKS CTX        the text the experts' inputs come from: two thirds the first half's text, one third Bob's source, in turns
  check MJF REF                            does the first half's file cover every expert tensor, with finite numbers?
  slice REF LAYER OUT.gguf [EVERY]         a small GGUF with that layer's two expert tensors (EVERY 8: only experts 0, 8, 16 ...)
  imatrix HESS LAYER OUT.gguf [EVERY]      its importance matrix, the diagonal of the input sums
  drift REF HESS PARTS OUT.tsv TYPE...     what each type costs each tensor, on every 8th expert
  gain REF HESS PARTS LAYERS OUT.json TYPE...   how much of that our rounding takes away, by type and side
  adjust IN.tsv GAIN.json OUT.tsv          the cost after our rounding
  order PLAN.json COST.tsv BASE            the layers, costliest first; + marks one with a tensor above BASE
  stamp FILE.gguf                          the file says it is IQ2_XXS (a mix keeps the release's own number for its main type)
  probes OUT KLD_WIKI KLD_CODE             one table for plain_correct.py, the mean of both texts, the release itself as the frame"""
import csv, json, os, re, sys

import numpy as np

RX = re.compile(r"^blk\.(\d+)\.ffn_(up|down)_exps\.weight$")


def reader(p):
    import gguf
    return gguf.GGUFReader(p)


def experts(r):
    kv = lambda k: next((int(f.contents()) for f in r.fields.values() if f.name.endswith(k)), 0)
    last = kv(".block_count") - kv(".nextn_predict_layers"); return [(int(m[1]), t) for t in r.tensors if (m := RX.match(t.name)) and int(m[1]) < last]


def cmd_list(ref): print(*sorted({i for i, _ in experts(reader(ref))}))


def cmd_text(calib, app, out, chunks, ctx):
    c = open(calib, encoding="utf-8").read(); code = []
    for d, _, fs in sorted(os.walk(app)):
        if any(x in d for x in ("node_modules", "/docs/changelog", "/.git")): continue
        for f in sorted(fs):
            if f.endswith((".js", ".mjs", ".py", ".sh", ".md", ".html")):
                t = open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
                if len(t) < 200000: code.append(t)
    code = "\n\n".join(code); n = int(ctx) * 4 * 3; ps = []; i = j = 0; want = int(chunks) * int(ctx) * 5  # more characters than the chunks can use
    def piece(s, a):
        b = s.find("\n", min(len(s), a + n)); b = len(s) if b < 0 else b + 1; return s[a:b], b
    while sum(map(len, ps)) < want and i < len(c):
        for _ in range(2):
            p, i = piece(c, i); ps.append(p)
        if j < len(code): p, j = piece(code, j); ps.append(p)
    if not j: sys.exit("nemopart: no source text")
    while sum(map(len, ps)) < want and j < len(code): p, j = piece(code, j); ps.append(p)
    open(out, "w", encoding="utf-8").write("\n\n".join(ps)); print(f"text: {i} characters of the first half's text and {j} of Bob's source, in turns")


def cmd_check(mjf, ref):
    r = reader(mjf); T = {t.name: t for t in r.tensors}; want = [t for _, t in experts(reader(ref))]
    miss = [t.name for t in want if t.name + ".out_sum2" not in T or t.name + ".counts" not in T]
    if miss: sys.exit(f"nemopart: mjf.gguf lacks {len(miss)} of {len(want)} expert tensors, e.g. {miss[0]}")
    for t in want:
        a = np.asarray(T[t.name + ".out_sum2"].data)
        if not np.isfinite(a).all() or not a.any(): sys.exit(f"nemopart: {t.name} has no usable numbers in mjf.gguf")
        if a.size != int(t.shape[1]) * int(t.shape[2]): sys.exit(f"nemopart: {t.name} has {a.size} numbers in mjf.gguf")
    ch = next((f.contents() for f in r.fields.values() if f.name.endswith("mjf.chunks")), "?"); print(f"first half: {len(want)} expert tensors, {ch} chunks read backwards")


def cmd_slice(ref, layer, out, every="1"):
    r = reader(ref); k = int(every); ts = [t for i, t in experts(r) if i == int(layer)]
    if len(ts) != 2: sys.exit(f"nemopart: layer {layer} has {len(ts)} expert tensors")
    al = int(r.alignment); pad = lambda n: -n % al
    # every key but the word list, which nothing here reads and which takes 7 seconds to open each time
    raw = np.memmap(ref, mode="r"); fs = [f for k, f in r.fields.items() if not k.startswith(("GGUF.", "tokenizer."))]
    head = raw[:8].tobytes() + np.uint64(len(ts)).tobytes() + np.uint64(len(fs)).tobytes() + b"".join(raw[int(f.offset):int(f.offset) + sum(int(p.nbytes) for p in f.parts)].tobytes() for f in fs)
    with open(out + ".part", "wb") as f:
        f.write(head); off = 0; ds = []
        for t in ts:
            ne = [int(x) for x in t.shape]; d = np.asarray(t.data).reshape(ne[2], -1)[::k]; ne[2] = len(d); nm = t.name.encode()
            f.write(np.uint64(len(nm)).tobytes() + nm + np.uint32(len(ne)).tobytes() + np.array(ne, np.uint64).tobytes() + np.uint32(int(t.tensor_type)).tobytes() + np.uint64(off).tobytes())
            off += d.nbytes + pad(d.nbytes); ds.append(d)
        f.write(b"\0" * pad(f.tell()))
        for d in ds: d.tofile(f); f.write(b"\0" * pad(d.nbytes))
    os.replace(out + ".part", out)


def load(hess, name):
    import torch
    return torch.load(os.path.join(hess, name + ".pt"), map_location="cpu", mmap=True)


def words_read(hess): i = json.load(open(os.path.join(hess, "info.json"))); return int(i["chunks"]), int(i["ctx"])


def cmd_imatrix(hess, layer, out, every="1"):
    import gguf, torch
    k = int(every); w = gguf.GGUFWriter(out, "imatrix"); w.add_type("imatrix"); w.add_array("imatrix.datasets", ["input sums"])
    ch, ctx = words_read(hess); w.add_uint32("imatrix.chunk_count", ch); w.add_uint32("imatrix.chunk_size", ctx)
    for s in ("down", "up"):
        n = f"blk.{layer}.ffn_{s}_exps.weight"; h = load(hess, n); g = h["H_in"].diagonal(dim1=-2, dim2=-1)[::k].float().numpy(); c = torch.as_tensor(h["n"])[::k].float().reshape(-1, 1).numpy()
        w.add_tensor(n + ".in_sum2", np.ascontiguousarray(g * c)); w.add_tensor(n + ".counts", np.ascontiguousarray(c))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def matrices(t, es):
    """experts es of a tensor as float32 [len(es), rows, columns]"""
    from gguf.quants import dequantize
    ne = [int(x) for x in t.shape]; d = np.asarray(t.data).reshape(ne[2], ne[1], -1)[es]; return np.asarray(dequantize(d, t.tensor_type), dtype=np.float32).reshape(len(es), ne[1], ne[0])


def dev():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def part(parts, L, ty): return {t.name: t for t in reader(f"{parts}/S-{L}-{ty}.gguf").tensors}


def cmd_drift(ref, hess, parts, out, *types):
    import gguf, torch
    D = dev(); R = experts(reader(ref)); words = int(np.prod(words_read(hess)))
    with open(out + ".part", "w") as f:
        for L in sorted({i for i, _ in R}):
            Q = {ty: part(parts, L, ty) for ty in types}
            for t in (t for i, t in R if i == L):
                K, N, E = (int(t.shape[i]) for i in (0, 1, 2)); m = int(Q[types[0]][t.name].shape[2]); k = -(-E // m); es = list(range(0, E, k))
                h = load(hess, t.name); n = torch.as_tensor(h["n"], dtype=torch.float64); W = torch.from_numpy(matrices(t, es)).to(D); go = torch.as_tensor(h["H_out_diag"]).double().to(D); share = float(n[es].sum() / n.sum().clamp(min=1))
                if len(es) != m or share <= 0: sys.exit(f"nemopart: the sample of {t.name} does not fit")
                s = {ty: 0.0 for ty in types}; dif = {}
                for ty in types:
                    q = Q[ty][t.name]
                    if q.tensor_type.name != ty: sys.exit(f"nemopart: {t.name} came out as {q.tensor_type.name}, not {ty}")
                    dif[ty] = torch.from_numpy(matrices(q, list(range(m)))).to(D) - W
                for i, e in enumerate(es):
                    if n[e] <= 0: continue
                    Hi = h["H_in"][e].to(D).float()
                    for ty in types: d = dif[ty][i]; s[ty] += 0.5 * float(n[e]) * float((((d @ Hi) * d).double().sum(-1) * go[e]).sum())
                for ty in types: bl, sz = gguf.GGML_QUANT_SIZES[Q[ty][t.name].tensor_type]; f.write(f"{t.name}\t{ty}\t{E * N * K // bl * sz}\t{max(s[ty] / share / words, 1e-15):.6g}\n")
            print(f"layer {L} priced on {m} experts", flush=True)
    os.replace(out + ".part", out)


def cmd_gain(ref, hess, parts, layers, out, *types):
    import gguf, torch
    sys.path.insert(0, os.environ["TP"]); import iq_round as iq
    D = dev(); R = experts(reader(ref)); g = {}
    for L in map(int, layers.split()):
        for t in (t for i, t in R if i == L):
            side = RX.match(t.name)[2]; h = load(hess, t.name); n = torch.as_tensor(h["n"], dtype=torch.float64); E = len(n)
            for ty in types:
                q = part(parts, L, ty)[t.name]; m = int(q.shape[2]); k = -(-E // m); ps = [p for p in range(m) if n[p * k] >= 128]; S = int(os.environ.get("GAIN_N", "8")); ps = ps[::max(1, len(ps) // S)][:S]
                if not ps: continue
                raw = np.asarray(q.data).reshape(m, -1, gguf.GGML_QUANT_SIZES[q.tensor_type][1])[ps]; es = [p * k for p in ps]
                with torch.no_grad(): _, a, b = iq.improve(ty, np.array(raw).reshape(-1, raw.shape[-1]), torch.from_numpy(matrices(t, es)), h["H_in"][es], D)
                w = n[es]; g.setdefault(side, {}).setdefault(ty, []).append(float((b.double() * w).sum() / (a.double() * w).sum().clamp(min=1e-30)))
        print(f"layer {L} rounded on a sample", flush=True)
    if {(s, ty) for s in g for ty in g[s]} != {(s, ty) for s in ("up", "down") for ty in types}: sys.exit("nemopart: a type has no sample")
    g = {s: {ty: float(np.exp(np.mean(np.log(np.maximum(v, 1e-6))))) for ty, v in x.items()} for s, x in g.items()}
    json.dump(g, open(out, "w"), indent=1); print("error left after our rounding: " + "; ".join(f"{s} " + ", ".join(f"{ty} x{v:.2f}" for ty, v in x.items()) for s, x in g.items()))


def cmd_adjust(src, gain, out):
    g = json.load(open(gain))
    with open(out, "w") as f:
        for n, ty, b, d in csv.reader(open(src), delimiter="\t"): f.write(f"{n}\t{ty}\t{b}\t{float(d) * g[RX.match(n)[2]][ty]:.6g}\n")


def cmd_order(plan, cost, base):
    ty = json.load(open(plan))["tensors"]; c = {}; up = set()
    for n, t, _, d in csv.reader(open(cost), delimiter="\t"):
        L = int(RX.match(n)[1])
        if ty[n] == t: c[L] = c.get(L, 0) + float(d)
        if ty[n] != base: up.add(L)
    print(*(f"{L}{'+' if L in up else ''}" for L in sorted(c, key=lambda L: -c[L])))


def cmd_stamp(f):
    import gguf
    k = reader(f).fields["general.file_type"]; at = int(k.offset) + sum(int(p.nbytes) for p in k.parts[:-1])
    with open(f, "r+b") as o: o.seek(at); o.write(np.uint32(int(gguf.LlamaFileType.MOSTLY_IQ2_XXS)).tobytes())
    if int(reader(f).fields["general.file_type"].contents()) != int(gguf.LlamaFileType.MOSTLY_IQ2_XXS): sys.exit("nemopart: the stamp went to the wrong place")


def cmd_probes(out, *tables):
    T = [{r[0]: r for r in csv.reader(open(p), delimiter="\t") if r and r[0].startswith("PROBE-")} for p in tables]
    with open(out, "w") as f:
        f.write("FRAME\t0\t0\n")
        for n in sorted(set.intersection(*map(set, T)), key=lambda x: int(x[6:])):
            v = [(float(t[n][1]), float(t[n][2])) for t in T]; f.write(f"{n}\t{sum(a for a, _ in v) / len(v):.6f}\t{sum(b * b for _, b in v) ** 0.5 / len(v):.6f}\n")


if __name__ == "__main__":
    globals()["cmd_" + sys.argv[1]](*sys.argv[2:])
