#!/usr/bin/env python3
"""regfetch.py WHAT DIR ...: small|brain (the whole model) MODEL REV | ist REPO REV ID | file REPO REV PATH BYTES | wiki. Run it through kc_download."""
import os, sys, zipfile

from huggingface_hub import hf_hub_download, snapshot_download

what, d, *a = sys.argv[1:]; small = ["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py", "LICENSE*"]
if what in ("small", "brain"):
    snapshot_download(a[0], revision=a[1], local_dir=d, allow_patterns=small + (["*.safetensors"] if what == "brain" else []))
elif what == "ist":
    for f in (f"Qwen4-35B-A3B-GSQ-RCO-{a[2]}-00001-of-00002.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"): hf_hub_download(a[0], f, revision=a[1], local_dir=d)
elif what == "file":
    p = hf_hub_download(a[0], a[2], revision=a[1], local_dir=d); n = os.path.getsize(p)
    if n != int(a[3]): sys.exit(f"regfetch: {a[2]} is {n} bytes, not {a[3]}")
elif what == "wiki":
    z = zipfile.ZipFile(hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset", local_dir=d))
    for split in ("train", "test"): open(os.path.join(d, f"wiki-{split}.txt"), "w").write(z.read(f"wikitext-2-raw/wiki.{split}.raw").decode("utf-8"))
else: sys.exit(f"regfetch: {what}?")
