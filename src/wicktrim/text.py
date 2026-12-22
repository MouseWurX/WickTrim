"""The text a run reads: public prose, and the model's own answers to your prompts when you give some."""
import json
import os
import random
import socket
import subprocess
import time
import urllib.request
import zipfile

from . import core

WIKI = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"


def wikitext(folder):
    """{'train', 'valid', 'test'}: paths of wikitext-2 (CC BY-SA), downloaded once"""
    out = {s: os.path.join(folder, f"wiki-{s}.txt") for s in ("train", "valid", "test")}
    if not all(os.path.isfile(p) for p in out.values()):
        os.makedirs(folder, exist_ok=True)
        z = os.path.join(folder, "wikitext-2.zip")
        try:
            urllib.request.urlretrieve(WIKI, z)
        except OSError as e:
            raise SystemExit(f"wicktrim: could not download the test text ({e}). Put wiki-train.txt, wiki-valid.txt and wiki-test.txt in {folder}, or try again online.")
        with zipfile.ZipFile(z) as f:
            for s, p in out.items():
                with open(p, "wb") as g:
                    g.write(f.read(f"wikitext-2-raw/wiki.{s}.raw"))
        os.remove(z)
    return out


def read_prompts(path):
    """one prompt a line, or .jsonl lines with "prompt" or "messages" -> lists of chat messages"""
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if path.endswith(".jsonl"):
                try:
                    r = json.loads(line)
                    m = r["messages"] if "messages" in r else [{"role": "user", "content": r["prompt"]}]
                except (ValueError, KeyError, TypeError):
                    raise SystemExit(f'wicktrim: {path} line {i} needs a "prompt" or "messages" entry')
                while m and m[-1].get("role") == "assistant":   # the model writes its own answer
                    m = m[:-1]
                if m:
                    out.append(m)
            else:
                out.append([{"role": "user", "content": line}])
    if not out:
        raise SystemExit(f"wicktrim: no prompts in {path}")
    return out


def split_prompts(prompts, seed=0):
    """(for the statistics, held back for the test): one in ten is held back, at least one when there are five or more"""
    p = list(prompts)
    random.Random(seed).shuffle(p)
    n = max(1, len(p) // 10) if len(p) >= 5 else 0
    return p[n:], p[:n]


class Server:
    """llama-server on this computer only, for as long as the `with` block runs"""

    def __init__(self, exe, model, log, env, ctx=8192):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = open(log, "w", encoding="utf-8", errors="replace")
        self.p = core.start([exe, "-m", model, "--host", "127.0.0.1", "--port", str(self.port), "-c", str(ctx), "-np", "1", "--jinja"],
                                  stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, **env})

    def ask(self, path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r) as f:
            return json.loads(f.read())

    def __enter__(self):
        while True:   # a big model takes minutes to load: wait as long as the program is alive
            if self.p.poll() is not None:
                raise SystemExit(f"wicktrim: llama-server stopped while loading the model. Full log: {self.log.name}")
            try:
                if self.ask("/health").get("status") == "ok":
                    return self
            except (OSError, ValueError):
                time.sleep(1)

    def __exit__(self, *_):
        self.p.terminate()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()


def answers(server, prompts, limit=1024, say=print):
    """[(the prompt as the model's chat template writes it, the model's own answer)]"""
    out = []
    for i, m in enumerate(prompts, 1):
        t = server.ask("/apply-template", {"messages": m})["prompt"]
        a = server.ask("/completion", {"prompt": t, "n_predict": limit, "temperature": 0.7, "seed": i, "cache_prompt": False})["content"]
        if a.strip():
            out.append((t, a))
        if i % 10 == 0 or i == len(prompts):
            say(f"  {i} of {len(prompts)} prompts answered")
    return out


def blend(pairs, plain, chars, piece=4000):
    """(text, spans): the answers and plain prose in turn, about `chars` characters. spans are [start, end, weight]: a
    prompt weighs 0 (the model never has to guess it), an answer and the prose 1"""
    text, spans, at, k = [], [], 0, 0
    def add(s, w):
        nonlocal at
        if s:
            text.append(s); spans.append([at, at + len(s), w]); at += len(s)
    i = 0
    while at < chars and (i < len(pairs) or k < len(plain)):
        if i < len(pairs):
            add(pairs[i][0], 0.0); add(pairs[i][1] + "\n\n", 1.0)
            size = len(pairs[i][0]) + len(pairs[i][1]); i += 1
        else:
            size = piece
        add(plain[k:k + size], 1.0); k += size
    return "".join(text), spans
