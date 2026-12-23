#!/usr/bin/env python3
"""freshfetch.py DIR WHAT ...: wiki | file REPO REV FILE BYTES | brain REPO REV | commit REPO SHA | name SIZE. Run it through kc_download.
KC_LOOK=1: the same calls, but nothing is downloaded: it asks whether each file is there and has the size this kit expects, with python's own library, so
it also works on the laptop before a pod is paid for."""
import os, sys, zipfile

NAME = {"11": "Muse-Glimmer-1.5-30B-WICK-3-R-IQ3_XXS.gguf", "12": "Muse-Glimmer-1.5-30B-WICK-12GB-R-IQ3_S.gguf", "14": "Muse-Glimmer-1.5-30B-WICK-14GB-R-Q3_K_M.gguf"}  # glimre-kit's names
d, what, *a = sys.argv[1:]; LOOK = os.environ.get("KC_LOOK") == "1"
if what == "name": print(NAME[a[0]]); sys.exit()
if LOOK or what == "commit":
    import urllib.request

    def there(url, name, size=0):
        h = {"User-Agent": "python-urllib", "Accept-Encoding": "identity"}; t = os.environ.get("HF_TOKEN", "")
        if t.startswith("hf_") and "//huggingface.co/" in url: h["Authorization"] = "Bearer " + t
        try: r = urllib.request.urlopen(urllib.request.Request(url, headers=h, method="HEAD"), timeout=30)
        except OSError as e: sys.exit(f"NOT THERE: {name}: {e}")
        n = int(r.headers.get("content-length") or 0)
        if size and n != size: sys.exit(f"WRONG SIZE: {name} is {n} bytes, not {size}")
        print("there:", name, n, "bytes")
else: from huggingface_hub import hf_hub_download, snapshot_download
if what == "commit": there("https://raw.githubusercontent.com/{}/{}/README.md".format(*a), " ".join(a))
elif what == "wiki":
    if LOOK: there("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", "wikitext-2"); sys.exit()
    z = zipfile.ZipFile(hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset", local_dir=d))
    open(os.path.join(d, "wiki-test.txt"), "w").write(z.read("wikitext-2-raw/wiki.test.raw").decode("utf-8"))
elif what == "brain":
    snapshot_download(a[0], revision=a[1], local_dir=d, allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py", "LICENSE*", "*.safetensors"])
elif what == "file":
    repo, rev, f, size = a
    if LOOK: there(f"https://huggingface.co/{repo}/resolve/{rev}/{f}", f"{repo} {f}", int(size)); sys.exit()
    p = hf_hub_download(repo, f, revision=rev, local_dir=d); n = os.path.getsize(p)
    if int(size) and n != int(size): sys.exit(f"freshfetch: {f} is {n} bytes, not {size}")
    print(p, n)
else: sys.exit(f"freshfetch: {what}?")
