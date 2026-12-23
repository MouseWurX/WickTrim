#!/usr/bin/env python3
"""restsrc.py REF.gguf OUT.gguf [--repo HF_REPO --rev COMMIT | --from FULL.gguf] [--only REGEX]: everything of NemoChonk outside the experts that the release holds at
Q8_0, at Mistral's own BF16, as a small GGUF for gguf_mix.py and llama-quantize. Read from Mistral's weights by byte range (about 10 GB, not the
63 GB of the whole model), PIECES at a time, each kept on disk as it lands so a second start goes on from there, with a line every few seconds, in the order the converter writes them (conversion/nemochonk.py). Every one is held against the release's: Q8_0 is within
about 1% of the full weight, so a wrong tensor or a wrong row order stops the run. --from takes them from another GGUF instead (dry runs)."""
import argparse, json, os, re, shutil, struct, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import gguf, numpy as np
from gguf.quants import dequantize, quantize

# release name -> Mistral's name, and whether the rows of its three updates are put one after the other (_reorder_updates)
NAMES = {"ffn_latent_down": "routed_expert_down_proj", "ffn_latent_up": "routed_expert_up_proj", "ssm_alpha": "attention.w_decay", "ssm_beta": "attention.w_beta",
         "indexer.attn_k": "attention.indexer.wk", "indexer.attn_q_b": "attention.indexer.wq_b", "indexer.proj": "attention.indexer.weights_proj",
         "attn_q": "attention.wq", "attn_k": "attention.wk", "attn_v": "attention.wv", "attn_output": "attention.wo", "attn_gate": "attention.wo_gate",
         "ffn_up": "ffn.ffn.w1", "ffn_down": "ffn.ffn.w2", "ffn_up_shexp": "shared_experts.w1", "ffn_down_shexp": "shared_experts.w2"}
TOP = {"output.weight": "output.weight", "token_embd.weight": "tok_embeddings.weight"}
RX = re.compile(r"blk\.(\d+)\.(" + "|".join(re.escape(x) for x in NAMES) + r")\.weight")
ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("out"); ap.add_argument("--repo"); ap.add_argument("--rev"); ap.add_argument("--from", dest="src"); ap.add_argument("--only"); ap.add_argument("--parts", help="folder for the pieces, default OUT.parts")
a = ap.parse_args(); PARTS = a.parts or a.out + ".parts"; PIECE = 32 << 20; T0 = time.time()


def log(s): print(f"[{time.time() - T0:.0f} s] {s}", flush=True)


def get(url, rng=None):
    for i in range(5):
        try:
            h = {"User-Agent": "python-urllib"}
            if os.environ.get("HF_TOKEN", "x") != "x": h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
            if rng: h["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:  # 30 s without a byte ends a try, and a piece that crawls is asked for again
                t0 = time.time(); d = bytearray()
                while b := r.read(1 << 20):
                    d += b
                    if time.time() - t0 > 90: raise OSError(f"{len(d)} bytes in 90 s")
                d = bytes(d)
            if rng and len(d) != rng[1] - rng[0]: raise OSError(f"{len(d)} bytes came, not {rng[1] - rng[0]}")
            return d
        except OSError as e:
            if i == 4: sys.exit(f"restsrc: {url.rsplit('/', 1)[-1]}: {e}")
            time.sleep(3 * 2 ** i)


r = gguf.GGUFReader(a.ref); want = [t for t in r.tensors if RX.fullmatch(t.name) or t.name in TOP]
left = [t.name for t in r.tensors if t.tensor_type.name == "Q8_0" and t not in want]
if left: sys.exit(f"restsrc: {len(left)} tensors at Q8_0 that this script does not know, e.g. {left[0]}")
if a.only: want = [t for t in want if re.search(a.only, t.name)]
if not want: sys.exit("restsrc: no parts outside the experts in " + a.ref)
if a.src:
    F = {t.name: t for t in gguf.GGUFReader(a.src).tensors}
    full = lambda t: dequantize(F[t.name].data, F[t.name].tensor_type).astype(np.float32)
else:
    U = f"https://huggingface.co/{a.repo}/resolve/{a.rev}/"; hp = json.loads(get(U + "params.json")); where = json.loads(get(U + "consolidated.safetensors.index.json"))["weight_map"]; heads = {}
    # the release counts an attention and the feed-forward after it as one block; Mistral's files count them apart
    blocks = re.findall(r"[M*][-E]?", hp["hybrid_layer_pattern"]); first = np.cumsum([0] + [len(b) for b in blocks])

    def head(f):
        if f not in heads: s = struct.unpack("<Q", get(U + f, (0, 8)))[0]; heads[f] = (8 + s, json.loads(get(U + f, (8, 8 + s))))
        return heads[f]
    def source(t):  # Mistral's name, the kind of part, the block
        if t.name in TOP: return TOP[t.name], "", ""
        i, k = RX.fullmatch(t.name).groups(); i = int(i)  # experts share their attention's number, a dense feed-forward has the next one
        return f"layers.{first[i] + (k in ('ffn_up', 'ffn_down'))}.{NAMES[k]}.weight", k, blocks[i]
    os.makedirs(PARTS, exist_ok=True); todo = []; total = 0
    for t in want:
        n = source(t)[0]; o, h = head(where[n]); h = h[n]; p, q = (o + x for x in h["data_offsets"])
        if h["dtype"] != "BF16": sys.exit(f"restsrc: {n} is {h['dtype']}, not BF16")
        for x in range(p, q, PIECE):
            f = f"{PARTS}/{n}.{x - p}"; y = min(q, x + PIECE); total += y - x
            if not (os.path.exists(f) and os.path.getsize(f) == y - x): todo.append((U + where[n], x, y, f))
    left_b = sum(y - x for _, x, y, _ in todo); log(f"{len(want)} parts, {total / 1e9:.2f} GB in all, {left_b / 1e9:.2f} GB to fetch in {len(todo)} pieces")
    def piece(j):
        u, x, y, f = j; d = get(u, (x, y)); open(f + ".tmp", "wb").write(d); os.replace(f + ".tmp", f); return y - x
    with ThreadPoolExecutor(int(os.environ.get("REST_AT_ONCE", 16))) as pool:
        came = 0; said = time.time(); t1 = time.time()
        for w in as_completed([pool.submit(piece, j) for j in todo]):
            came += w.result()
            if time.time() - said > 10 or came == left_b: said = time.time(); log(f"fetched {came / 1e9:.2f} of {left_b / 1e9:.2f} GB, {came / 1e6 / max(said - t1, .1):.0f} MB/s")

    def full(t):
        n, k, b = source(t); h = head(where[n])[1][n]; size = h["data_offsets"][1] - h["data_offsets"][0]
        d = np.concatenate([np.fromfile(f"{PARTS}/{n}.{x}", "<u2") for x in range(0, size, PIECE)])
        x = (d.astype(np.uint32) << 16).view(np.float32).reshape(h["shape"])
        if k in ("ssm_beta", "attn_k", "attn_v") and "M" in b: g = hp["gdp"]; x = x.reshape(g["n_qk_heads"], g["num_householder"], -1, x.shape[1]).swapaxes(0, 1).reshape(x.shape)  # _reorder_updates
        return x
al = int(r.alignment); pad = lambda n: -n % al; raw = np.memmap(a.ref, mode="r"); worst = {}; D = []
said = time.time()
for num, t in enumerate(want):
    if time.time() - said > 10: said = time.time(); log(f"held {num} of {len(want)} parts against the release")
    x = full(t); ne = [int(v) for v in t.shape]
    while len(ne) > 2 and ne[-1] == 1: ne.pop()
    if x.size != int(np.prod(ne)) or x.shape[-1] != ne[0]: sys.exit(f"restsrc: {t.name} is {x.shape}, the release has {ne}")
    rows = t.data.reshape(-1, t.data.shape[-1]); x = x.reshape(-1, ne[0]); bad = tot = 0.0; q = []  # 16,384 rows at a time: the word tables would take 10 GB of memory at once
    for p in range(0, len(x), 16384):
        b = x[p:p + 16384]; y = dequantize(rows[p:p + 16384], t.tensor_type).astype(np.float32).reshape(b.shape); bad += float(np.square(b - y, dtype=np.float64).sum()); tot += float(np.square(b, dtype=np.float64).sum()); q.append(quantize(b, gguf.GGMLQuantizationType.BF16))
    e = (bad / max(tot, 1e-60)) ** .5; k = (RX.fullmatch(t.name) or [0, 0, t.name])[2]; c = worst.setdefault(k, [0, 0.0, 0]); c[0] += 1; c[1] = max(c[1], e); c[2] += x.size * 2
    if not np.isfinite(e) or e > 0.02: sys.exit(f"restsrc: {t.name} is {100 * e:.1f}% away from the release's: wrong tensor or order")
    D.append((t.name, ne, np.concatenate(q)))
# every key but the word list, as nemopart.py's slices: llama-quantize needs the model's sizes
fs = [f for k, f in r.fields.items() if not k.startswith(("GGUF.", "tokenizer."))]
with open(a.out + ".part", "wb") as f:
    f.write(raw[:8].tobytes() + np.uint64(len(D)).tobytes() + np.uint64(len(fs)).tobytes() + b"".join(raw[int(x.offset):int(x.offset) + sum(int(p.nbytes) for p in x.parts)].tobytes() for x in fs)); off = 0
    for n, ne, d in D: f.write(np.uint64(len(n)).tobytes() + n.encode() + np.uint32(len(ne)).tobytes() + np.array(ne, np.uint64).tobytes() + np.uint32(int(gguf.GGMLQuantizationType.BF16)).tobytes() + np.uint64(off).tobytes()); off += d.nbytes + pad(d.nbytes)
    f.write(b"\0" * pad(f.tell()))
    for _, _, d in D: d.tofile(f); f.write(b"\0" * pad(d.nbytes))
os.replace(a.out + ".part", a.out); shutil.rmtree(PARTS, ignore_errors=True); log("written")
for k, (n, e, b) in worst.items(): print(f"rest: {k}: {n} at BF16, {b / 1e6:.1f} MB, at most {100 * e:.2f}% away from the release's")
