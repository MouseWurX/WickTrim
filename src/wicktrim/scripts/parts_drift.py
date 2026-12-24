#!/usr/bin/env python3
r"""What do the output head and the word embeddings cost at each type? They sit outside the layers, so plain_drift.py doesn't
see them.

    parts_drift.py --ref ref-bf16.gguf --parts parts.pt --quantize llama-quantize --types "IQ4_XS Q5_K Q6_K Q8_0" \
                   --work DIR --out parts.tsv

parts.pt comes from hess_hf.py --parts: for every word read, the head's input, the gradient at the word's embedding and the
word's weight. llama-quantize itself writes the two tensors at each type, from a small file that holds only them.
  head        the real KL divergence: the odds from the squeezed head against the full head's, on the same inputs (up to
              --rows words)
  embeddings  1/2 (g . (e' - e))^2 summed over the words, g the gradient at the embedding: plain_drift.py's estimate, one
              row at a time
Both are per word read, times the word's weight, so they add up with plain_drift.py's rows and plain_plan.py can trade them
against the layers. When the head and the embeddings are one tensor, the two costs are added. A part hess_hf.py could not
price gets no row and is named. Writes rows: name, type, bytes, drift.

Checked on Qwen3 0.6B. On a full-size model it is unproven in our lab, as we have yet to test it.
"""

import argparse, os, subprocess, sys

import numpy as np
import torch

HEAD, EMB = "output.weight", "token_embd.weight"


def small_file(ref, out):
    """REF's header with only the head and the embeddings in it"""
    import gguf

    r = gguf.GGUFReader(ref)
    T = {t.name: t for t in r.tensors}
    use = [T[n] for n in (HEAD, EMB) if n in T]
    if EMB not in T:
        sys.exit(f"parts_drift: {ref} has no {EMB}")
    raw = np.memmap(ref, mode="r")
    start = min(int(t.field.offset) for t in r.tensors)
    al = int(r.alignment)
    pad = lambda n: -n % al
    head = bytearray(raw[:start].tobytes())
    head[8:16] = np.uint64(len(use)).tobytes()  # magic, version, then the number of tensors
    with open(out, "wb") as f:
        f.write(head)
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
        for t in use:
            t.data.tofile(f)
            f.write(b"\0" * pad(int(t.n_bytes)))


def read(path):
    """{name: (float32 rows, type, bytes)}"""
    import gguf

    out = {}
    for t in gguf.GGUFReader(path).tensors:
        ne = [int(x) for x in t.shape if int(x) > 1]
        out[t.name] = (
            torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), np.float32).reshape(ne[1], ne[0])),
            t.tensor_type.name,
            int(t.n_bytes),
        )
    return out


def head_cost(W, Q, h, w, scale, tokens, rows, dev, seed=0, batch=256):
    """sum of w KL(full || squeezed) over the words, per word read; above `rows` weighted words, an even random draw of them"""
    at = torch.nonzero(w > 0).flatten()
    full = len(at)
    if full > rows:
        at = at[torch.randperm(full, generator=torch.Generator().manual_seed(seed))[:rows]]
    W, Q, s = W.to(dev), Q.to(dev), 0.0
    for i in range(0, len(at), batch):
        j = at[i : i + batch]
        x = h[j].to(dev).float()
        lp = torch.log_softmax(scale * (x @ W.T), -1)
        lq = torch.log_softmax(scale * (x @ Q.T), -1)
        s += float(((lp.exp() * (lp - lq)).sum(-1).double() * w[j].to(dev)).sum())
    return s * full / max(len(at), 1) / tokens


def emb_cost(W, Q, ids, g, scale, tokens, batch=8192):
    """half the squared change of the loss at each word, per word read (the word's weight is already in its gradient)"""
    s = 0.0
    for i in range(0, len(ids), batch):
        k = ids[i : i + batch].long()
        s += float((((Q[k] - W[k]).double() * scale * g[i : i + batch].double()).sum(-1) ** 2).sum())
    return 0.5 * s / tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--quantize", required=True)
    ap.add_argument("--types", default="IQ4_XS Q5_K Q6_K Q8_0")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=16384)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    d = torch.load(a.parts)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    sc = d["scale"]
    small = os.path.join(a.work, "parts-ref.gguf")
    small_file(a.ref, small)
    W = {n: v[0] for n, v in read(small).items()}
    tied = HEAD not in W
    for n, k in ((EMB, "ids"), *(() if tied else ((HEAD, "h"),))):
        if k in d and k == "ids" and int(d["ids"].max()) >= len(W[n]) or d["g"].shape[1] != W[n].shape[1]:
            sys.exit(f"parts_drift: {n} is {tuple(W[n].shape)} in {a.ref}, not the shape the text was read with")
    can = {
        EMB: sc.get("embeddings") is not None and (not tied or sc.get("head") is not None),
        HEAD: not tied and sc.get("head") is not None,
    }
    for n, ok in can.items():
        if not ok and n in W:
            print(f"parts_drift: {n} has no price (hess_hf.py said why); it stays out of the plan")
    if not any(can.values()):
        sys.exit("parts_drift: neither part has a price")
    import gguf

    out, seen, width = [], set(), W[EMB].shape[1]
    for t in a.types.split():
        if width % gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[t]][0]:
            print(f"parts_drift: {t} does not fit rows of {width}")
            continue  # llama-quantize stops hard on these two
        f = os.path.join(a.work, f"parts-{t}.gguf")
        r = subprocess.run(
            [
                a.quantize,
                "--allow-requantize",
                "--token-embedding-type",
                t.lower(),
                "--output-tensor-type",
                t.lower(),
                small,
                f,
                "Q8_0",
                str(a.threads),
            ],
            capture_output=True,
            text=True, errors="replace",
        )
        if r.returncode:
            sys.exit(f"parts_drift: llama-quantize to {t}: " + (r.stdout + r.stderr)[-400:])
        Q = read(f)
        for n in (HEAD, EMB):
            if not can[n]:
                continue
            q, ty, nb = Q[n]
            if (n, ty) in seen:
                continue
            c = 0.0
            if n == HEAD or tied:
                c += head_cost(W[n], q, d["h"], d["w"], sc["head"], d["tokens"], a.rows, dev)
            if n == EMB:
                c += emb_cost(W[n], q, d["ids"], d["g"], sc["embeddings"], d["tokens"])
            seen.add((n, ty))
            out.append((n, ty, nb, c))
            print(f"parts_drift: {n} at {ty}: {nb / 1e6:.0f} MB, drift {c:.4g} a word", flush=True)
        os.remove(f)
    os.remove(small)
    if not out:
        sys.exit("parts_drift: none of the types fits")
    with open(a.out + ".part", "w") as f:
        f.writelines(f"{n}\t{ty}\t{nb}\t{c:.6g}\n" for n, ty, nb, c in out)
    os.replace(a.out + ".part", a.out)


if __name__ == "__main__":
    main()
