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

    def compiler_missing(self):
        """what building the part tests' reader still needs, or None"""
        if shutil.which("g++") and os.path.isfile(os.path.join(self.root, "src", "llama-model.h")):
            return None
        return "a C++ compiler (g++) and llama.cpp's source are needed to test every part of the model. Install g++ (Linux: build-essential, Mac: xcode-select --install, Windows: run WickTrim inside WSL)."

    def eyes_missing(self):
        """what testing a model on pictures still needs, or None"""
        d = os.path.dirname(self.tools.get("llama-perplexity") or "")
        if os.path.isfile(os.path.join(self.root, "tools", "mtmd", "mtmd.h")) and any(os.path.isfile(os.path.join(d, n)) for n in ("libmtmd.so", "libmtmd.dylib", "libmtmd.dll.a")):
            return None
        return f"llama.cpp's picture library (libmtmd) was not found beside {d or 'its programs'}. Build all of llama.cpp, tools included."

    def __getitem__(self, tool):
        if not self.tools.get(tool):
            raise SystemExit(f"wicktrim: {tool} was not found in {self.root}. Build llama.cpp there, or name its folder with --llama.")
        return self.tools[tool]

    def env(self, tool="llama-quantize"):
        """the variables a llama.cpp tool or one of our scripts needs"""
        e = {"PYTHONPATH": os.pathsep.join(x for x in (self.gguf_py, os.environ.get("PYTHONPATH", "")) if x), "PYTHONUTF8": "1"}
        if tool != "llama-bench":   # a card is to multiply full weights in 32 bits, not in the 16 bits of the file. The speed test runs as everybody runs it
            e["GGML_CUDA_CUBLAS_COMPUTE_TYPE"] = "f32"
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
