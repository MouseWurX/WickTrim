#!/usr/bin/env python3
"""Check a downloaded Hugging Face snapshot against the hashes Hugging Face lists for that exact revision.

    hf_verify.py REPO REVISION LOCAL_DIR [--workers N]

Big (LFS) files are checked by sha256, small files by their git blob id. A mismatch, or a *.safetensors file that the
repository lists and the disk lacks, stops the run. Exit 0 and one summary line when everything matches; exit 1 with one
line per bad file otherwise.
"""

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

CHUNK = 16 << 20


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path):
    size = os.path.getsize(path)
    h = hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def expected(siblings):
    """{name: (kind, hash, size)} from model_info(files_metadata=True).siblings or plain dicts (tests)."""
    out = {}
    for s in siblings:
        get = (lambda k: s.get(k)) if isinstance(s, dict) else (lambda k: getattr(s, k, None))
        name = get("rfilename")
        lfs = get("lfs")
        if lfs:
            lget = (lambda k: lfs.get(k)) if isinstance(lfs, dict) else (lambda k: getattr(lfs, k, None))
            out[name] = ("sha256", lget("sha256"), lget("size"))
        else:
            out[name] = ("blob", get("blob_id"), get("size"))
    return out


def check(want, local_dir, workers=8):
    """Returns (bad lines, files checked). Checks every file on disk that the repo lists, and that every listed
    *.safetensors file is on disk."""
    bad = []
    jobs = []
    for name, (kind, digest, size) in sorted(want.items()):
        path = os.path.join(local_dir, name)
        if not os.path.isfile(path):
            if name.endswith(".safetensors"):
                bad.append(f"{name}: missing")
            continue
        if not digest:
            bad.append(f"{name}: Hugging Face lists no hash")
            continue
        if size is not None and os.path.getsize(path) != size:
            bad.append(f"{name}: size {os.path.getsize(path)}, Hugging Face lists {size}")
            continue
        jobs.append((name, kind, digest, path))
    fn = {"sha256": sha256_file, "blob": git_blob_sha1}
    with ThreadPoolExecutor(max(1, workers)) as ex:
        got = list(ex.map(lambda j: fn[j[1]](j[3]), jobs))
    for (name, kind, digest, _), g in zip(jobs, got):
        if g != digest:
            bad.append(f"{name}: {kind} {g}, Hugging Face lists {digest}")
    return bad, len(jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("revision")
    ap.add_argument("local_dir")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from huggingface_hub import HfApi

    info = HfApi().model_info(a.repo, revision=a.revision, files_metadata=True)
    want = expected(info.siblings or [])
    if not any(n.endswith(".safetensors") for n in want):
        print(f"hf_verify: {a.repo}@{a.revision} lists no safetensors files")
        return 1
    bad, n = check(want, a.local_dir, a.workers)
    if bad:
        for line in bad:
            print(f"hf_verify: {line}")
        return 1
    print(f"download checksums match Hugging Face: {n} files, {a.repo}@{a.revision}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
