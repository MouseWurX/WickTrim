"""Finding llama.cpp and reading GGUF files."""
import os
import re
import shutil
import subprocess
import sys

TOOLS = ("llama-quantize", "llama-imatrix", "llama-perplexity", "llama-bench", "llama-completion")


class Llama:
    """a llama.cpp checkout that has been built: the tools, the converter and the gguf Python module of the same version"""

    def __init__(self, path=None):
        self.root = os.path.abspath(os.path.expanduser(path or os.environ.get("LLAMA_CPP", "llama.cpp")))
        self.tools = {t: self._find(t) for t in TOOLS + ("llama-server",)}
        self.converter = os.path.join(self.root, "convert_hf_to_gguf.py")
        self.gguf_py = os.path.join(self.root, "gguf-py")
        if os.path.isdir(self.gguf_py) and self.gguf_py not in sys.path:
            sys.path.insert(0, self.gguf_py)

    def _find(self, tool):
        exe = tool + (".exe" if os.name == "nt" else "")
        for d in ("build/bin", "build/bin/Release", "bin", ""):
            p = os.path.join(self.root, d, exe)
            if os.path.isfile(p):
                return p
        return shutil.which(exe)

    def missing(self):
        out = [t for t in TOOLS if not self.tools[t]]
        if not os.path.isfile(self.converter):
            out.append("convert_hf_to_gguf.py")
        if not os.path.isdir(self.gguf_py):
            out.append("gguf-py")
        return out

    def __getitem__(self, tool):
        if not self.tools.get(tool):
            raise SystemExit(f"wicktrim: {tool} was not found in {self.root}. Build llama.cpp there, or name its folder with --llama.")
        return self.tools[tool]

    def env(self, tool="llama-quantize"):
        """the variables a llama.cpp tool or one of our scripts needs"""
        e = {"PYTHONPATH": os.pathsep.join(x for x in (self.gguf_py, os.environ.get("PYTHONPATH", "")) if x), "PYTHONUTF8": "1"}
        d = os.path.dirname(self.tools.get(tool) or "")
        if d and os.name != "nt":
            e["LD_LIBRARY_PATH"] = os.pathsep.join(x for x in (d, os.environ.get("LD_LIBRARY_PATH", "")) if x)
        return e

    def has_planner(self):
        """llama-quantize picks types for a file size by itself since 2026 (--target-size)"""
        r = subprocess.run([self["llama-quantize"], "--help"], capture_output=True, text=True, errors="replace", env={**os.environ, **self.env()})
        return "--target-size" in r.stdout + r.stderr

    def version(self):
        r = subprocess.run(["git", "-C", self.root, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True) if shutil.which("git") else None
        return r.stdout.strip() if r and r.returncode == 0 else "unknown"


def tensors(path):
    """{name: (type name, bytes, shape as [row width, rows, ...])} of a GGUF"""
    import gguf
    return {t.name: (t.tensor_type.name, int(t.n_bytes), [int(x) for x in t.shape]) for t in gguf.GGUFReader(path).tensors}


PLAIN = ("F32", "F16", "BF16", "F64")


def planned(stock, have):
    """the tensors the planner may choose for: layer weights the stock file squeezes and the statistics cover"""
    return [n for n, (t, _, sh) in stock.items() if re.match(r"blk\.\d+\..+\.weight$", n) and t not in PLAIN
            and len([x for x in sh if x > 1]) in (2, 3) and n in have]


# small matrices that every layer's output passes through: between layers, into the state-space layers, and the readers of an n-gram table or an index.
# llama-quantize leaves them alone for some model families and squeezes them to the file's main type for others. On Qwen 4 that cost our 3-bit
# file a third of its closeness, for 0.23 GB
JOINING = re.compile(r"(?:^|\.)(?:output_)?hc_|\.ple_(?:key|value)\.|\.ssm_(?:alpha|beta)|\.indexer")


def joining(q8, names, unseen=(), share=0.015):
    """the small weights to keep at 8 bits instead of planning or squeezing them, as lists of one kind each, most useful first: the joining matrices, then
    any other layer weight the planner has no price for. Together they stay under a share of the layers' bytes at 8 bits. q8: tensors() of the 8-bit copy"""
    layers, kinds = {n.split(".")[1] for n in names}, {}
    for n, (t, b, sh) in q8.items():
        m = re.match(r"(?:blk\.(\d+)\.|output_hc_)(.+)\.weight$", n)
        if m and t not in PLAIN and n not in unseen and (m[1] is None or m[1] in layers) and len([x for x in sh if x > 1]) >= 2:
            kinds.setdefault(m[2] if m[1] else n, []).append(n)
    known, room, out = set(names), share * sum(b for n, (_, b, _) in q8.items() if n.startswith("blk.")), []
    size = lambda k: sum(q8[n][1] for n in kinds[k])
    pick = [k for k, ns in kinds.items() if JOINING.search(ns[0]) or not known & set(ns)]
    for k in sorted(pick, key=lambda k: (not JOINING.search(kinds[k][0]), size(k))):
        if size(k) <= room:
            room -= size(k)
            out.append(sorted(kinds[k]))
    return out


HEAD, EMBED = "output.weight", "token_embd.weight"


def part_types(width):
    """what the output head and the word embeddings may become, by the width of their rows"""
    return ("IQ3_S", "IQ4_XS", "Q5_K", "Q6_K", "Q8_0") if width % 256 == 0 else ("Q4_0", "Q5_0", "Q8_0")


def squeezed(st, plan):
    """{kind: type} of the weights a file stores under 8 bits though nobody planned them. Layers of one kind count once"""
    return {re.sub(r"^blk\.\d+\.", "", n): t for n, (t, _, sh) in st.items() if n not in plan and t not in PLAIN and t != "Q8_0" and len([x for x in sh if x > 1]) > 1}


def pattern(names):
    """one short regular expression that matches exactly these layer tensors: layers with the same parts share a group"""
    by = {}
    for n in names:
        m = re.match(r"blk\.(\d+)\.(.+)\.weight$", n)
        by.setdefault(int(m[1]), set()).add(m[2])
    groups = {}
    for layer, parts in by.items():
        groups.setdefault(tuple(sorted(parts)), []).append(layer)
    alt = ["(?:" + "|".join(map(str, sorted(ls))) + r")\.(?:" + "|".join(p.replace(".", r"\.") for p in ps) + ")" for ps, ls in sorted(groups.items())]
    return r"^blk\.(?:" + "|".join(alt) + r")\.weight$"


WIDE = ("IQ2_XXS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q5_K", "Q6_K", "Q8_0")   # rows that divide by 256
NARROW = ("Q2_0", "MXFP4", "IQ4_NL", "Q5_0", "Q8_0")                                 # any other row


def ladder(stock, names):
    """the types to try. Where most of the bytes sit in rows the 256-wide types can't hold, the narrow ones"""
    wide = sum(stock[n][1] for n in names if stock[n][2][0] % 256 == 0)
    return WIDE if wide * 2 >= sum(stock[n][1] for n in names) else NARROW


# the stock recipes a size can be named by, smallest first
STOCK = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_XS", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K")
ALIAS = {"2": "IQ2_XXS", "3": "IQ3_XXS", "4": "IQ4_XS", "5": "Q5_K_M", "6": "Q6_K"}


def parse_size(s):
    """'3' or '3bit' or 'IQ3_XXS' -> ('IQ3_XXS', None); '14GB' -> (None, 14e9); '13.5GiB' -> (None, ...)"""
    t = s.strip().upper().replace(" ", "").replace("-", "_")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(GB|GIB|G|MB|MIB|M)", t)
    if m:
        return None, int(float(m[1]) * {"GB": 1e9, "G": 1e9, "MB": 1e6, "M": 1e6, "GIB": 2 ** 30, "MIB": 2 ** 20}[m[2]])
    t = re.sub(r"_?BITS?$", "", t)
    t = ALIAS.get(t, t)
    if t not in STOCK:
        raise SystemExit(f"wicktrim: unknown size '{s}'. Give bits (2, 3, 4, 5, 6), a file size (14GB) or a llama.cpp type ({', '.join(STOCK)}).")
    return t, None
