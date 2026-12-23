#!/usr/bin/env python3
"""casfetch.py small|big MODEL REV DIR [WORK_REPO TABLES WIKI]: the model's small files (for the rehearsal), or its weights, the first run's
drift tables and wikitext-2."""
import os, shutil, sys, zipfile

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

what, model, rev, dst = sys.argv[1:5]; small = ["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py", "LICENSE*"]
snapshot_download(model, revision=rev, local_dir=dst, allow_patterns=small + (["*.safetensors"] if what == "big" else []))
if what == "big":
    work, tables, wiki = sys.argv[5:8]; os.makedirs(tables, exist_ok=True)
    for s in HfApi().model_info(work).siblings:
        f = s.rfilename
        if f.startswith("files/err-") and f.endswith(".tsv"): shutil.copy(hf_hub_download(work, f, local_dir=wiki + "-t"), os.path.join(tables, os.path.basename(f)))
    z = zipfile.ZipFile(hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset", local_dir=wiki))
    for split in ("train", "valid", "test"): open(os.path.join(wiki, f"wiki-{split}.txt"), "w").write(z.read(f"wikitext-2-raw/wiki.{split}.raw").decode("utf-8"))
    print("tables", len(os.listdir(tables)))
