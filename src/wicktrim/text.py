"""The text a run reads: public prose and source code, and the model's own answers to your prompts when you give some."""
import io
import json
import os
import random
import re
import socket
import subprocess
import time
import urllib.request
import zipfile

from . import core

WIKI = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
# source code in C, Python, Rust and JavaScript: (GitHub project, commit, which files). No project is in two parts, so nothing is ever tested on
# code that the plan or the rounding has seen. Licences, in this order: MIT, Apache-2.0, MIT or Apache-2.0, MIT; Zlib, BSD-3, MIT; MIT, BSD-3, MIT or Apache-2.0, MIT
CODE = {
    "train": (("lua/lua", "febad3d2559631411aaa9916597617ed5a76a185", r"[^/]+\.[ch]"),
              ("psf/requests", "76dfda3dbbe33933fa68700320ad889a3b97aa6a", r"src/.*\.py"),
              ("serde-rs/serde", "0233d417233589e5429d6235cacdb93d738d543a", r"(serde|serde_core|serde_derive)/src/.*\.rs"),
              ("jquery/jquery", "1bb74a971d615351d3b9af62ef8a0f0e4b1a6286", r"src/.*\.js")),
    "valid": (("madler/zlib", "3a4e51569cbdf19726935cd308e69d395d051935", r"(?!crc32\.h|inffixed\.h|trees\.h)[^/]+\.[ch]"),
              ("pallets/click", "656c391b60c93f2cb052967f7e9c66a8d678900d", r"src/.*\.py"),
              ("axios/axios", "c044b62edc4eca49a19928a12cd480d706054e9f", r"lib/.*\.js")),
    "test": (("jqlang/jq", "5971d496f989aaa88538b61db498e9b4790fe1d2", r"src/(?!parser|lexer)[^/]+\.[ch]"),
             ("pallets/jinja", "b09c8735acaa4c2672efd24a254c417c161c0ded", r"src/.*\.py"),
             ("sharkdp/fd", "d5e53849ce96ee1dd8a9a8daa50942bc820d7811", r"src/.*\.rs"),
             ("preactjs/preact", "de320a8d1ddda6a1b67713479366f9d66c236ff9", r"(src|hooks/src|compat/src)/.*\.js")),
}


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


def turns(texts, piece, most=None):
    """texts in turn, a piece of each at a time, until all are used up or there are `most` characters. A piece ends at a line's end"""
    at, out, size = [0] * len(texts), [], 0
    while (most is None or size < most) and any(a < len(t) for a, t in zip(at, texts)):
        for i, t in enumerate(texts):
            if at[i] < len(t):
                end = t.find("\n", at[i] + piece) + 1 or len(t)
                out.append(t[at[i]:end]); size += end - at[i]; at[i] = end
    return "".join(out)


def from_zip(data, files):
    """the text of a GitHub zip's files whose path matches, biggest first: small ones are mostly licence and imports"""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        use = [i for i in z.infolist() if re.fullmatch(files, i.filename.split("/", 1)[-1])]
        return "\n".join(z.read(i).decode("utf-8", "replace").replace("\r\n", "\n") for i in sorted(use, key=lambda i: (-i.file_size, i.filename)))


def code(folder, get=None):
    """{'train', 'valid', 'test'}: paths of source code from other people's projects, downloaded once at fixed commits"""
    def fetch(url):
        with urllib.request.urlopen(url) as r:
            return r.read()
    out = {s: os.path.join(folder, f"code-{s}.txt") for s in CODE}
    for s, p in out.items():
        if os.path.isfile(p):
            continue
        os.makedirs(folder, exist_ok=True)
        try:
            texts = [from_zip((get or fetch)(f"https://codeload.github.com/{repo}/zip/{commit}"), files) for repo, commit, files in CODE[s]]
        except OSError as e:
            raise SystemExit(f"wicktrim: could not download the source code to test on ({e}). Put code-train.txt, code-valid.txt and code-test.txt in {folder}, or try again online.")
        with open(p + ".part", "w", encoding="utf-8", newline="") as f:
            f.write(turns(texts, 8000, 1_500_000))
        os.replace(p + ".part", p)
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


def blend(pairs, plain, chars, piece=4000, turn=None):
    """(text, spans): the answers and plain prose in turn, about `chars` characters. spans are [start, end, weight]: a
    prompt weighs 0 (the model never has to guess it), an answer and the prose 1. turn: {"before", "after"}, what the chat template writes around an answer:
    the prose then stands in turns of its own, which weigh 0"""
    text, spans, at, k = [], [], 0, 0
    def add(s, w):
        nonlocal at
        if s:
            text.append(s); spans.append([at, at + len(s), w]); at += len(s)
    i = 0
    while at < chars and (i < len(pairs) or k < len(plain)):
        if i < len(pairs):
            add(pairs[i][0], 0.0); add(pairs[i][1] + ("" if turn else "\n\n"), 1.0); add(turn["after"] if turn else "", 0.0)
            size = len(pairs[i][0]) + len(pairs[i][1]); i += 1
        else:
            size = piece
        if turn and k < len(plain):
            add(turn["before"], 0.0); add(plain[k:k + size], 1.0); add(turn["after"], 0.0)
        else:
            add(plain[k:k + size], 1.0)
        k += size
    return "".join(text), spans
