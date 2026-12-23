#!/usr/bin/env python3
"""joinparts.py REF.gguf OUT.gguf: only the small Qwen 4 parts our planner never planned, written from the BF16 reference, for gguf_mix.py to
take: the matrices between layers (hc_*) at Q8_0, the n-gram reader (ple_key, ple_value), ssm_beta_alpha and output_hc_* at BF16, which are the types in
IST's file and in the JOIN arm of q4parts-kit; and token_embd at Q8_0 for the embedding arm. Prints the bytes. Same input, same file, byte for byte."""
import re, sys

import gguf, numpy as np

ref, out = sys.argv[1:]; T = gguf.GGMLQuantizationType
WANT = [(r"blk\.\d+\.hc_(attn|ffn)_(down|up|inject|down_inject)\.weight", T.Q8_0), (r"token_embd\.weight", T.Q8_0),
        (r"blk\.\d+\.(ple_key|ple_value|ssm_beta_alpha)\.weight", T.BF16), (r"output_hc_(up|down)\.weight", T.BF16)]
w = gguf.GGUFWriter(out + ".part", "qwen4exp"); n = {}
for t in gguf.GGUFReader(ref).tensors:
    q = next((q for r, q in WANT if re.fullmatch(r, t.name)), None)
    if q is None: continue
    if t.tensor_type == T.F32 and q == T.BF16 or int(t.shape[0]) % 32: q = t.tensor_type  # nothing to squeeze, or too narrow for a block
    if q == t.tensor_type: d = np.array(t.data)
    else: d = gguf.quants.quantize(gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32), q)
    w.add_tensor(t.name, d, raw_dtype=q); k = "embedding" if t.name == "token_embd.weight" else "joining"; c = n.setdefault(k, [0, 0]); c[0] += 1; c[1] += int(d.nbytes)
if set(n) != {"embedding", "joining"}: sys.exit(f"joinparts: found only {n}")
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
import os; os.replace(out + ".part", out)
print("joinparts:", ", ".join(f"{k} {a} tensors {b / 1e9:.3f} GB" for k, (a, b) in n.items()))
