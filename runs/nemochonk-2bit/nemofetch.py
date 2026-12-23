#!/usr/bin/env python3
"""nemofetch.py DIR REPO REV FILE BYTES: the shipped brain as one GGUF (or: DIR wiki). Run it through kc_download."""
import os, sys, zipfile

from huggingface_hub import hf_hub_download

d, what, *a = sys.argv[1:]
if what == "wiki":
    z = zipfile.ZipFile(hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset", local_dir=d))
    for s in ("train", "test"): open(os.path.join(d, f"wiki-{s}.txt"), "w").write(z.read(f"wikitext-2-raw/wiki.{s}.raw").decode("utf-8"))
else:
    p = hf_hub_download(what, a[1], revision=a[0], local_dir=d); n = os.path.getsize(p)
    if n != int(a[2]): sys.exit(f"nanofetch: {a[1]} is {n} bytes, not {a[2]}")
    print(p, n)
