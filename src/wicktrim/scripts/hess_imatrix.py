#!/usr/bin/env python3
"""An importance matrix for llama-quantize, from input statistics that are already there.

  hess_imatrix.py STATS_DIR OUT.gguf

The importance matrix is the diagonal of hess_hf.py's H_in, so the text does not have to be read a second time. It covers only the
weights that have statistics; llama-quantize gives the others no weighting."""

import json, os, sys

import gguf, numpy as np, torch


def main():
    d, out = sys.argv[1:3]
    info = {}
    if os.path.exists(os.path.join(d, "info.json")):
        info = json.load(open(os.path.join(d, "info.json")))
    fs = sorted(f for f in os.listdir(d) if f.endswith(".weight.pt"))
    if not fs:
        sys.exit(f"hess_imatrix: no input sums in {d}")
    w = gguf.GGUFWriter(out, "imatrix")
    w.add_type("imatrix")
    w.add_array("imatrix.datasets", ["input sums"])
    w.add_uint32("imatrix.chunk_count", int(info.get("chunks") or 1))
    w.add_uint32("imatrix.chunk_size", int(info.get("ctx") or 512))
    for f in fs:
        h = torch.load(os.path.join(d, f), map_location="cpu", mmap=True)
        g = h["H_in"].diagonal(dim1=-2, dim2=-1).float().reshape(-1, h["H_in"].shape[-1]).numpy()
        n = torch.as_tensor(h["n"], dtype=torch.float32).reshape(-1, 1).numpy()
        w.add_tensor(f[:-3] + ".in_sum2", np.ascontiguousarray(g * n))
        w.add_tensor(f[:-3] + ".counts", np.ascontiguousarray(n))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"hess_imatrix: {len(fs)} tensors -> {out}")


if __name__ == "__main__":
    main()
