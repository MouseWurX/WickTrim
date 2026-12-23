#!/usr/bin/env python3
"""The small steps of nemorest.sh.
  split REF.gguf DIR           DIR/m-00001-of-00002.gguf (all but the experts) and DIR/m-00002-of-00002.gguf (the experts), which the engine opens as one
                               model. A test file is then 5 GB beside one copy of the experts, instead of 53 GB every time
  arms REF.gguf ARMS.tsv       the test files: name, level, regex of the tensors that change
  types REST.gguf LEVEL OUT    llama-quantize's list for one level; IQ3_XXS only where llama-imatrix has numbers for it
  level FILE.gguf LEVEL        stop if a tensor did not become LEVEL (the ones IQ3_XXS leaves alone are not used)
  router REF.gguf OUT.gguf T   the routers (which expert a word goes to), F32 in the release, at T; llama-quantize never touches them
  report OUT_DIR ARMS.tsv REF.gguf REST.gguf"""
import json, os, re, sys

import numpy as np
import gguf
from gguf.quants import quantize

EXP = re.compile(r"_exps\.weight$")
G = {"output": r"^output\.weight$", "embeddings": r"^token_embd\.weight$", "shared experts": r"\.ffn_(up|down)_shexp\.weight$", "dense layers": r"\.ffn_(up|down)\.weight$",
     "joining matrices": r"\.ffn_latent_(up|down)\.weight$", "small attention parts": r"\.(ssm_(alpha|beta)|indexer\.(attn_k|attn_q_b|proj))\.weight$"}
ATT = r"\.attn_(q|k|v|output|gate)\.weight$"
LOW = ("output", "embeddings", "shared experts", "mixing attention")  # the big ones, tried at IQ3_XXS too
ne = lambda t: [int(x) for x in t.shape]
size = lambda t, ty: int(np.prod(ne(t))) // gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[ty]][0] * gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[ty]][1]


def write(out, head, nkv, D, al):  # D: name, sizes, type, bytes (anything with tofile)
    pad = lambda n: -n % al; off = 0
    with open(out + ".part", "wb") as f:
        f.write(head[:8] + np.uint64(len(D)).tobytes() + np.uint64(nkv).tobytes() + head[24:])
        for n, s, ty, d in D: f.write(np.uint64(len(n)).tobytes() + n.encode() + np.uint32(len(s)).tobytes() + np.array(s, np.uint64).tobytes() + np.uint32(int(ty)).tobytes() + np.uint64(off).tobytes()); off += d.nbytes + pad(d.nbytes)
        f.write(b"\0" * pad(f.tell()))
        for _, _, _, d in D: d.tofile(f); f.write(b"\0" * pad(d.nbytes))
    os.replace(out + ".part", out)


def key(name, ty, v): b = name.encode(); return np.uint64(len(b)).tobytes() + b + np.uint32({"u16": 2, "i32": 5}[ty]).tobytes() + {"u16": np.uint16, "i32": np.int32}[ty](v).tobytes()


def regexes(r):
    names = {t.name for t in r.tensors}; M = sorted({int(n.split(".")[1]) for n in names if n.endswith("ssm_alpha.weight")}); P = sorted({int(n.split(".")[1]) for n in names if n.endswith(".attn_q.weight")} - set(M))
    at = lambda b: r"^blk\.(" + "|".join(map(str, b)) + ")" + ATT; k = -(-len(M) // 3)
    return {**G, "mixing attention": at(M), "plain attention": at(P), **{f"mixing attention, {w} third": at(M[i * k:(i + 1) * k]) for i, w in enumerate(("front", "middle", "back")) if M[i * k:]}}


def main(cmd, ref, *a):
    r = gguf.GGUFReader(ref); T = {t.name: t for t in r.tensors}
    if cmd == "split":
        raw = np.memmap(ref, mode="r"); head = raw[:min(int(t.field.offset) for t in r.tensors)].tobytes(); nkv = int(np.frombuffer(head[16:24], np.uint64)[0]); al = int(r.alignment); os.makedirs(a[0], exist_ok=True)
        if any(k.startswith("split.") for k in r.fields): sys.exit("nemorest: already a split file")
        for i in (0, 1):
            D = [(t.name, ne(t), t.tensor_type, t.data) for t in r.tensors if bool(EXP.search(t.name)) == bool(i)]; k = key("split.no", "u16", i) + key("split.count", "u16", 2) + key("split.tensors.count", "i32", len(T))
            # keys as the second file needs them: its place in the set, and the alignment both are written with
            write(os.path.join(a[0], f"m-0000{i + 1}-of-00002.gguf"), head + k if not i else head[:24] + k, nkv + 3 if not i else 3, D, al); print(f"part {i + 1}: {len(D)} tensors, {sum(d[3].nbytes for d in D) / 1e9:.2f} GB")
        if al != 32: sys.exit("nemorest: alignment is not 32")
    elif cmd == "arms":
        X = regexes(r); left = [n for n, t in T.items() if t.tensor_type.name == "Q8_0" and not any(re.search(x, n) for x in X.values())]
        if left: sys.exit(f"nemorest: no group holds {left[0]} and {len(left) - 1} more")
        with open(a[0], "w") as f:
            n = 0
            for g, x in X.items():
                if not any(re.search(x, k) for k in T): sys.exit(f"nemorest: no tensor in group {g}")
                for l in (["IQ4_XS"] if "third" in g else ["Q5_K", "IQ4_XS"] + ["IQ3_XXS"] * (g in LOW)): n += 1; f.write(f"A{n}\t{g}\t{l}\t{x}\n")
            for l in ("Q8_0", "Q4_0"): n += 1; f.write(f"A{n}\trouters\t{l}\t\\.ffn_gate_inp\\.weight$\n")
            for l in ("Q6_K", "Q5_K", "IQ4_XS"): n += 1; f.write(f"A{n}\tall but the routers\t{l}\t{'|'.join(x for g, x in X.items() if 'third' not in g)}\n")
        print(n, "test files")
    elif cmd == "types":
        X = regexes(r); low = a[0] == "IQ3_XXS"
        with open(a[1], "w") as f:
            for n in T: f.write(f"^{re.escape(n)}$={'bf16' if low and not any(re.search(X[g], n) for g in LOW) else a[0].lower()}\n")
    elif cmd == "level":
        X = regexes(r); bad = [f"{n} {t.tensor_type.name}" for n, t in T.items() if t.tensor_type.name != a[0] and (a[0] != "IQ3_XXS" or any(re.search(X[g], n) for g in LOW))]
        if bad: sys.exit(f"nemorest: {len(bad)} tensors are not {a[0]}: {bad[:3]}")
        print(f"{a[0]}: {len(T)} tensors")
    elif cmd == "router":
        fs = [f for k, f in r.fields.items() if not k.startswith(("GGUF.", "tokenizer."))]; raw = np.memmap(ref, mode="r"); q = gguf.GGMLQuantizationType[a[1]]
        D = [(t.name, ne(t), q, quantize(np.asarray(t.data, np.float32), q)) for t in r.tensors if t.name.endswith("ffn_gate_inp.weight")]
        write(a[0], raw[:24].tobytes() + b"".join(raw[int(x.offset):int(x.offset) + sum(int(p.nbytes) for p in x.parts)].tobytes() for x in fs), len(fs), D, int(r.alignment)); print(f"{a[1]}: {len(D)} routers, {sum(d[3].nbytes for d in D) / 1e6:.0f} MB")
    elif cmd == "report": report(ref, a, T)
    else: sys.exit(__doc__)


def report(ref, a, T):
    out, arms, full = a; K = {}
    for w in ("kld", "kld-code"):
        for l in open(f"{out}/{w}/kld.tsv"):
            if not l.startswith("#"): v = l.rstrip("\n").split("\t"); K.setdefault(v[0], {})["wiki" if w == "kld" else "code"] = [float(v[1]), float(v[2])]
    F = {t.name: t for t in gguf.GGUFReader(full).tensors}; rows = []
    for l in open(arms):
        n, g, ty, x = l.rstrip("\n").split("\t"); m = [t for k, t in T.items() if re.search(x, k)]
        rows.append({"arm": n, "part": g, "type": ty, "bytes": sum(size(t, ty) for t in m), "now": sum(int(t.n_bytes) for t in m), "full": sum(int((F.get(t.name) or t).n_bytes) for t in m), "kld": K.get(n)})
    now = K["NOW"]; print("KLD against the model with every one of these parts at Mistral's own BF16 (wiki, code). Experts as Mistral ships them.\nas shipped (all at Q8_0): %.5f %.5f" % (now["wiki"][0], now["code"][0])); print(f"{'part':34}{'type':9}{'GB now':>8}{'GB then':>9}{'wiki':>10}{'code':>10}")
    for x in rows: k = x["kld"]; print(f"{x['part']:34}{x['type']:9}{x['now'] / 1e9:8.3f}{x['bytes'] / 1e9:9.3f}" + (f"{k['wiki'][0]:10.5f}{k['code'][0]:10.5f}" if k and len(k) == 2 else "  not scored"))
    for ty in ("Q5_K", "IQ4_XS"):
        s = [x for x in rows if x["type"] == ty and "third" not in x["part"]]; a = [x for x in s if x["part"].startswith("all")]; s = [x for x in s if x not in a]
        if a and all(x["kld"] for x in a + s): print(f"all at {ty}: {a[0]['kld']['wiki'][0]:.5f} wiki, {a[0]['kld']['code'][0]:.5f} code; the parts alone add up to {sum(x['kld']['wiki'][0] for x in s):.5f}, {sum(x['kld']['code'][0] for x in s):.5f}")
    two = {k: v for k, v in K.items() if k.startswith("TWO")}
    if two: print("in our 2-bit file, same yardstick:"); [print(f"  {k:12}" + " ".join(f"{t} {v[t][0]:.5f}" for t in v)) for k, v in two.items()]
    json.dump({"now": now, "rows": rows, "two": two}, open(f"{out}/result.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
