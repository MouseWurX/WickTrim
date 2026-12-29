"""The text a run reads: public prose and source code, and the model's own answers to your prompts when you give some."""
import hashlib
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

from . import core, net
from .scripts.part_sweep import TEXTS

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

# open textbooks as LaTeX: real analysis and differential equations (CC BY-SA 4.0, Jiri Lebl); logic (CC BY 4.0) and inquiry-based linear algebra (CC BY-SA 3.0);
# higher mathematics from Evan Chen's Napkin (CC BY-SA 4.0) and Robert Beezer's linear algebra (GFDL)
MATH = {
    "train": (("jirilebl/ra", "e6b8e692c1bddb48612a92ac6d1a503a744f02a3", r"ch-.*\.tex"), ("jirilebl/diffyqs", "27b9e725d757eb61dccb38dcb7e1a3cbe7250799", r"ch-.*\.tex")),
    "valid": (("OpenLogicProject/OpenLogic", "1ddda7282059ba98bd5a3b4d9f51340d2b907834", r"content/.*\.tex"), ("siefkenj/IBLLinearAlgebra", "ff4149ededb4f546f25a825bd16816a387bef627", r"book/modules/.*\.tex")),
    "test": (("vEnhance/napkin", "905d550127c20da701c079abf5a248a77bfa6235", r"tex/.*\.tex"), ("rbeezer/fcla", "80047cc1e14d584fafcb4e2cdc818e63e293ac45", r"latex/sections/.*\.tex")),
}
# journal articles from PubMed Central's open files: (article and version, md5 of its text). Every one is CC BY, and none is in two parts
PMC = "https://pmc-oa-opendata.s3.amazonaws.com/{0}/{0}.txt"
PAPERS = {
    "medicine": {
        "train": (("PMC11332549.1", "71f9b4c7dee79cbd0d2ec5db184b2918"), ("PMC12320330.1", "084e7dd891b53da0e4e9781caad36a6c"), ("PMC10082515.1", "3da676d9a956b223addc2942ab02a885"),
                  ("PMC11764325.1", "3b26b2da2cd08f9a15844c241bb7ee69"), ("PMC12407290.1", "d5be5a3af45da1faf134398876fbfd99"), ("PMC11549560.1", "2608b49a2b5a5cb405b0c6b8467e52f5"),
                  ("PMC10590147.1", "1314d568b71a534d7ef15bfd000766c3"), ("PMC11147926.1", "86a2416dcfc9b4bd1d91683c560d7e87"), ("PMC12350139.1", "4dd4b4ce8a47ccf03f431c7133e53262"),
                  ("PMC12365799.1", "870018c2a6fe3632fe1bf67263cf00ba"), ("PMC12237659.1", "21d2616dd1d320d6eb6e5bd8ee822c2b"), ("PMC10834206.1", "e6848f0c5663b593141b0c3e4930b1d4")),
        "valid": (("PMC11284182.1", "e89f26912aa850a0bba9b4e7b9729668"), ("PMC10239090.1", "597fdaeaaa7dc1531681237ce995bce2"), ("PMC11886541.1", "2844a1fe2da24ef5261c137bf19259b8"),
                  ("PMC12602160.1", "c2ef57eb25c4a4d0a56f7ae22724779d"), ("PMC11264098.1", "8019ed8945b888126c068f62997ec8c1"), ("PMC10003979.1", "db27535127383b708e422d965e711c4a")),
        "test": (("PMC11810624.1", "1b80c6dc4599fb4a394c2067ed063d50"), ("PMC10227096.1", "6899d6aca4102e97158148a100d3b5ad"), ("PMC12070175.1", "8412e95c5b17868224392ca05377a181"),
                 ("PMC11947594.1", "2dfe8fb37c33c627f76aaed691413427"), ("PMC11401681.1", "29b9a0dffc553001cbc5e7d88e6573e5"), ("PMC12295310.1", "0d8f888e0457047332305f6140ad9c1d"),
                 ("PMC11122771.1", "72766e93e8766b4e625ba82bd9e7a7aa"), ("PMC12640134.1", "adcea9058186af0c93ea20250b561782"), ("PMC10055383.1", "f3301dca64ab183917f13dd11ab8469d"),
                 ("PMC11365001.1", "87eb4319fee72bbdcff8d5caef3a8c6f"), ("PMC11032169.1", "bd5731fe875a7410df655854802fa742"), ("PMC11515517.1", "24c3d059d82061e057bff905701824c0"),
                 ("PMC10137250.1", "eab01ff2129fc10d956bb9af2d71e51c"), ("PMC10997606.1", "0e32aa44475aeff726c2ece7d3d60938"), ("PMC11110906.1", "50fe9f42ab94b8e135c019be9fa0589f"),
                 ("PMC11989273.1", "57b6a2b55c4a6eaca8cec393c1ada2d5")),
    },
    "science": {
        "train": (("PMC11211428.1", "1334508fcf54586762deea51dbd71195"), ("PMC11474802.1", "fba610a01d23bd18560d95345b4948f6"), ("PMC10858911.1", "757eebcec70602cdf69750f7cabb9aed"),
                  ("PMC10835330.1", "67df7da6330c0a0fc517f8ac1c4865d4"), ("PMC12029182.1", "db815342ed2074642e4f07451bbc4c2b"), ("PMC11941336.1", "b2404ace709ee6666e4724fc53dce06b"),
                  ("PMC10143947.1", "5ae7057924c0ccd16704effbe25b38e3"), ("PMC11331070.1", "c1d7d9fde2907d3e3031ac92b3f3de16"), ("PMC10175586.1", "8eaea5ee1ebeffc9380ccf60f7fe86a3"),
                  ("PMC10273226.1", "e1b33d8c5523ccf821fb394f09aa1902")),
        "valid": (("PMC10447242.1", "450cecc2a813d0a2150f1f48d1a6cb85"), ("PMC11527884.1", "b3dff0ddf8225decb003740b8f74d3e7"), ("PMC10373875.1", "a141ececfdaee209590999f992041f17"),
                  ("PMC11449480.1", "6b521d4fbbaf434b70159cc29d022a40"), ("PMC12298904.1", "acf78d5b427f5fc43335fefefc54ddec"), ("PMC11338630.1", "e18f6da896767f2e38cfbce1ebd2e23d"),
                  ("PMC11051482.1", "0908b984d3e0c3e3cadca13f02c60961")),
        "test": (("PMC10427714.1", "b6fcbebc7d24f5563eaaf3971be87a0a"), ("PMC11514314.1", "da742dbb9aca75a03c000deb66e16fc0"), ("PMC12064707.1", "46fda5ebbf0aafa595be3c263b4706c2"),
                 ("PMC10758834.1", "b411a3ac87b186076d347ab89ded508b"), ("PMC10820406.1", "a287b31b373a8c6510accdd851f9429b"), ("PMC10167675.1", "1b6888aac070a99674db6202f427d9ee"),
                 ("PMC10067837.1", "20233327a3d46478bcfeb4edce79388c"), ("PMC11503811.1", "d536165e94d3683adcf895c315cf71bc"), ("PMC11977973.1", "ec260653c49799d1e4dbca69dd3188e2"),
                 ("PMC11053059.1", "88d87c40e5a274bab05f80baacea7603"), ("PMC10625985.1", "a4b786c6f8086734cc6df5d5920f4b7e"), ("PMC10095905.1", "f7e71c2f2764dbb69a4e331166030f7f"),
                 ("PMC11643608.1", "232ed4defc7806234fae05d7d534c6f6")),
    },
}
# chats in which an assistant calls functions and mostly gets their answers back, on many kinds of work: Nous Research's own (Apache-2.0)
TOOLS = "https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1/resolve/dae3e1d28cfbcf4b915c04ea1e072030529b4bda/func-calling.json"
# long chats: a coding agent at work on real bug reports, a hundred turns each (Nebius, CC BY 4.0). (address, bytes, how many chats are looked at)
LONG = ("https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/resolve/35455389ab51bf5e2306bfd436ef72d0f98bf882/trajectories.parquet", 2079503354, 128)
LEAST = 0.02   # the smallest share of the text that the rounding learns from that each kind may have. In the text we picked the chats have about 5% each, the rest 16% to 19%
# what a run reads, in this order, as reports call it
KINDS = dict(zip(TEXTS, ("Wikipedia", "code", "medicine", "science and engineering", "math", "tool calls", "long chats"), strict=True))
CHATS = ("tools", "long")   # these are chats, the others plain text


def wikitext(folder):
    """{'train', 'valid', 'test'}: paths of wikitext-2 (CC BY-SA), downloaded once"""
    out = {s: os.path.join(folder, f"wiki-{s}.txt") for s in ("train", "valid", "test")}
    if not all(os.path.isfile(p) for p in out.values()):
        os.makedirs(folder, exist_ok=True)
        z = os.path.join(folder, "wikitext-2.zip")
        try:
            b = net.read(WIKI)
            with open(z, "wb") as f:
                f.write(b)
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


def download(url):
    return net.read(url)


def once(folder, name, make, ends="txt"):
    """{'train', 'valid', 'test'}: paths of one kind of text, made by make(part) the first time"""
    out = {s: os.path.join(folder, f"{name}-{s}.{ends}") for s in ("train", "valid", "test")}
    for s, p in out.items():
        if os.path.isfile(p):
            continue
        os.makedirs(folder, exist_ok=True)
        try:
            t = make(s)
        except OSError as e:
            raise SystemExit(f"wicktrim: could not download the text on {KINDS[name]} to test on ({e}). Put {', '.join(map(os.path.basename, out.values()))} in {folder}, or try again online.")
        with open(p + ".part", "w", encoding="utf-8", newline="") as f:
            f.write(t)
        os.replace(p + ".part", p)
    return out


def github(sources, get):
    return turns([from_zip(get(f"https://codeload.github.com/{repo}/zip/{commit}"), files) for repo, commit, files in sources], 8000, 1_500_000)


def code(folder, get=download):
    """source code from other people's projects, at fixed commits"""
    return once(folder, "code", lambda s: github(CODE[s], get))


def math(folder, get=download):
    """textbooks, without the lines that are only LaTeX's own comments"""
    return once(folder, "math", lambda s: re.sub(r"(?m)^[ \t]*%.*\n", "", github(MATH[s], get)))


def article(t):
    """an article from its abstract to its references: no names, addresses, thanks or list of sources"""
    t = t.replace("\r\n", "\n")
    start = re.search(r"(?m)^(\d*\.? ?(ABSTRACT|INTRODUCTION|BACKGROUND)):?$", t, re.I)
    t = t[start.start():] if start else t.rsplit("=" * 20, 1)[-1]
    end = re.search(r"(?m)^(\d*\.? ?(REFERENCES|SUPPLEMENTARY.{0,30}|SUPPORTING INFORMATION|ACKNOWLEDGE?MENTS?|FUNDING.{0,30}|AUTHORS?.{0,3} CONTRIBUTIONS?|(DATA|CODE) .{0,20}AVAILABILITY.*|(CONFLICTS?|DECLARATION).{0,40}|ETHICS .*|ABBREVIATIONS)):?$", t[len(t) // 3:], re.I)
    return (t[:len(t) // 3 + end.start()] if end else t).strip() + "\n\n"


def papers(folder, name, get=download):
    """open journal articles, each checked against the md5 that PubMed Central gives for that version"""
    def one(k, md5):
        b = get(PMC.format(k))
        if hashlib.md5(b).hexdigest() != md5:
            raise SystemExit(f"wicktrim: {PMC.format(k)} is not the article it was when WickTrim was made")
        return article(b.decode("utf-8", "replace"))
    return once(folder, name, lambda s: turns([one(*p) for p in PAPERS[name][s]], 8000))


def tools(folder, get=download):
    """chats with tool calls, as {"messages", "tools"}. No function is in two parts, and a chat whose functions are is left out. At most five chats offer the
    same ones: hundreds are one job on other pages"""
    parts, share = {}, ("train",) * 5 + ("valid",) * 3 + ("test",) * 4

    def split():
        taken = {}
        for c in json.loads(get(TOOLS)):
            m = [{"role": {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}[x["from"]], "content": x["value"]} for x in c["conversations"]]
            t = json.loads(c["tools"])
            names = frozenset(x["function"]["name"].lower().replace("_", "").rstrip("s") for x in t)
            of = {share[int(hashlib.sha256(n.encode()).hexdigest(), 16) % 12] for n in names}
            if len(of) == 1 and any("<tool_call>" in x["content"] for x in m if x["role"] == "assistant") and taken.get(names, 0) < 5:
                taken[names] = taken.get(names, 0) + 1
                parts.setdefault(of.pop(), []).append({"messages": m[1:] if m[0]["role"] == "system" else m, "tools": t})
        return parts
    return once(folder, "tools", lambda s: json.dumps((parts or split())[s]), "json")


class Far(io.RawIOBase):
    """a big file on the web, of which only the parts that are asked for are read"""

    def __init__(self, url, size):
        self.url, self.size, self.at = url, size, 0

    def readable(self):
        return True

    seekable = readable

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n=-1):
        n = self.size - self.at if n is None or n < 0 else min(n, self.size - self.at)
        if n <= 0:
            return b""
        b = net.read(self.url, (self.at, self.at + n - 1))
        self.at += len(b)
        return b


def trajectories(url, size, most):
    import pyarrow.parquet as pq

    f = pq.ParquetFile(Far(url, size))
    return next(f.iter_batches(batch_size=most, row_groups=[0], columns=["repo", "resolved", "trajectory", "tools"])).to_pylist()


def as_chat(row, most=60_000, page=3000):
    """an agent's work as {"messages", "tools"}, about `most` characters of it. Its orders are the same in every chat, so only the bug report stays, and what a
    tool sent back is cut to a page: the words that count are the assistant's"""
    bare = lambda x: {k: bare(v) for k, v in x.items() if v is not None} if isinstance(x, dict) else [bare(v) for v in x] if isinstance(x, list) else x
    M, size = [], 0
    for m in row["trajectory"]:
        c = m["content"] or ""
        if m["role"] == "system":
            continue
        if m["role"] == "user" and (told := re.search(r"<issue_description>\s*(.*?)\s*</issue_description>", c, re.S)):
            c = f"Fix this in {row['repo']}:\n\n{told[1]}"
        elif m["role"] == "tool":
            c = f"<tool_response>\n{c[:page] + (chr(10) + '[cut]' if len(c) > page else '')}\n</tool_response>"
        else:   # its orders told it to work in named phases: those headings and mentions go with the orders
            c = re.sub(r"(?mi)^#+ *.*(phase|reading|running|exploration|test creation|fix analysis|implementation|verification|final review).*\n?|^.*\bphases?\b.*\n?", "", c)
        for call in m["tool_calls"] or ():
            x = {"name": call["function"]["name"], "arguments": json.loads(call["function"]["arguments"])}
            c += f"\n<tool_call>\n{json.dumps(x, ensure_ascii=False)}\n</tool_call>"
        M.append({"role": m["role"], "content": c.strip()})
        size += len(c)
        if size > most and m["role"] == "assistant":
            return {"messages": M, "tools": bare(row["tools"])}
    return None   # too short to be a long chat


def long(folder, get=trajectories):
    """long chats. No project is in two parts, and none has two chats"""
    parts, share = {}, ("train", "valid", "test", "test")

    def split():
        seen = set()
        for r in get(*LONG):
            if r["resolved"] and r["repo"] not in seen and (c := as_chat(r)):
                parts.setdefault(share[len(seen) % 4], []).append(c)
                seen.add(r["repo"])
        return parts
    return once(folder, "long", lambda s: json.dumps((parts or split())[s]), "json")


def in_turn(*lists):
    """chats of several kinds as one list, a chat at a time from the kind that has had the fewest characters"""
    lists, had, out = [list(L) for L in lists], [0] * len(lists), []
    while any(lists):
        i = min((i for i, L in enumerate(lists) if L), key=lambda i: had[i])
        out.append(lists[i].pop(0))
        had[i] += sum(len(q) + len(a) for q, a in out[-1])
    return out


def shares(text, spans, sources, step=1000, look=80):
    """{kind: its share of the words that count}. sources: {kind: what it could have come from}. Read off the finished text, a look every `step` letters, so
    that a kind that got lost anywhere on the way there shows. Words that two kinds share count for both. Your own prompts' answers are in no source and don't count here"""
    had, known = dict.fromkeys(sources, 0), 0
    for a, b, w in spans:
        for i in range(a, b, step) if w else ():
            n = min(step, b - i)
            x = text[i:i + min(look, n)]
            of = [k for k, s in sources.items() if x in s] if x.strip() else []
            for k in of:
                had[k] += n
            known += n * bool(of)
    return {k: n / (known or 1) for k, n in had.items()}


def covered(had):
    """stops a run whose text lacks one of the kinds in KINDS. They are asked for by name: what is missing can't be seen in the text itself"""
    if gone := [k for k in KINDS if had.get(k, 0) < LEAST]:
        raise SystemExit(f"wicktrim: the text that the rounding learns from has too little of these kinds: {', '.join(f'{KINDS[k]} ({had.get(k, 0):.1%})' for k in gone)}. "
                         f"Each needs {LEAST:.0%} or more, because a squeezed model can lose the jobs it wasn't shown. Look at {', '.join(k + '-train.' + ('json' if k in CHATS else 'txt') for k in gone)} in the text folder")


def every(folder):
    """{kind: {'train', 'valid', 'test'}}: all that a run reads"""
    return {"wiki": wikitext(folder), "code": code(folder), **{n: papers(folder, n) for n in PAPERS}, "math": math(folder), "tools": tools(folder), "long": long(folder)}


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


def blend(pairs, plain, chars, piece=4000, turn=None, chats=(), share=7, chatty=1):
    """(text, spans): the answers and plain prose in turn, about `chars` characters. spans are [start, end, weight]: a
    prompt weighs 0 (the model never has to guess it), an answer and the prose 1. turn: {"before", "after"}, what the chat template writes around an answer:
    the prose then stands in turns of its own, which weigh 0. chats: lists of pairs that belong together, about `chatty` characters in `share` of all but `pairs`"""
    text, spans, at, k, c, chatted = [], [], 0, 0, 0, 0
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
        while c < len(chats) and chatted * (share - chatty) < k * chatty:
            for q, x in chats[c]:
                add(q, 0.0); add(x, 1.0)
                chatted += len(q) + len(x)
            add("" if turn else "\n\n", 0.0)
            c += 1
    return "".join(text), spans


def learned(kinds, chats, chars, pairs=(), turn=None):
    """the text that the importance matrix and the rounding learn from -> (text, spans, each kind's share). kinds: every()'s files. chats: {kind: its chats, written}"""
    plain = {}
    for n in kinds:
        if n not in CHATS:
            with open(kinds[n]["train"], encoding="utf-8") as f:
                plain[n] = f.read()
    t, spans = blend(list(pairs), turns(list(plain.values()), 4000, chars), chars, turn=turn, chats=in_turn(*(chats[n] for n in CHATS)), share=len(kinds), chatty=2)
    return t, spans, shares(t, spans, {**plain, **{n: "\n".join(x for c in chats[n] for _, x in c) for n in CHATS}})
