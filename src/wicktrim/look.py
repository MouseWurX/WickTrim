"""wicktrim look: what a run on a model would need, from the first bytes of its files. Nothing big is downloaded and nothing is tested. The start script
asks this before it sets anything up, so a model that can't work costs nothing."""
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from math import prod

from .scripts.part_sweep import KEPT, LOOKS, NEEDS_IM, PICTURES, SIGHT, TEXTS, TYPES, fits as row_fits

HUB = "https://huggingface.co"
CONVERTS = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/conversion/__init__.py"
OWN = ("dory2",)   # model types that WickTrim brings a PyTorch class for
FLOAT = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2}
CARD = 14e9        # bytes of a file that leaves a 16 GB card room to work: the default size
SPARE = 20e9       # disk for the tests, beside the model's own copies


class Cant(SystemExit):
    pass


def get(url, token=None, part=None):
    """a small file, or the bytes `part` (first, last) of a big one"""
    head = {"User-Agent": "wicktrim", **({"Authorization": f"Bearer {token}"} if token else {}), **({"Range": f"bytes={part[0]}-{part[1]}"} if part else {})}
    for wait in (5, 20, 60, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=60) as r:
                if part and r.status != 206:
                    raise OSError(f"{url} doesn't answer with a part of the file")
                return r.read()
        except urllib.error.HTTPError as e:   # too many visitors, or a fault on their side: it passes
            if e.code not in (429, 500, 502, 503, 504) or wait is None:
                raise
            time.sleep(wait)


def header(read):
    """{weight: (type, shape)} of a .safetensors file. read(first, last): its bytes"""
    n = int.from_bytes(read(0, 7), "little")
    return {k: (v["dtype"], v["shape"]) for k, v in json.loads(read(8, 7 + n)).items() if k != "__metadata__"}


def of_folder(path):
    """(config, {weight: (type, shape)}) of a model on this computer"""
    if not os.path.isfile(c := os.path.join(path, "config.json")):
        raise Cant(f"wicktrim: {path} has no config.json. Give a Hugging Face model folder (the original weights, not a GGUF).")
    W = {}
    for f in sorted(f for f in os.listdir(path) if f.endswith(".safetensors")):
        with open(os.path.join(path, f), "rb") as h:
            def read(a, b):
                h.seek(a)
                return h.read(b - a + 1)
            W.update(header(read))
    with open(c, encoding="utf-8") as f:
        return json.load(f), W


def of_hub(name, token=None, fetch=get):
    """the same for a model on Hugging Face, from its config and the first bytes of its weight files"""
    at = f"{HUB}/{name}/resolve/main/"
    try:
        files = [x["rfilename"] for x in json.loads(fetch(f"{HUB}/api/models/{name}", token))["siblings"]]
        shards = sorted(f for f in files if f.endswith(".safetensors") and "/" not in f)
        if "config.json" not in files or not shards:
            what = "only has GGUF files" if any(f.lower().endswith(".gguf") for f in files) else "has no config.json with .safetensors weights"
            raise Cant(f"wicktrim: {name} {what}. Give the original model that it was made from.")
        if any(f.startswith("model-") for f in shards):   # some makers put the same weights there twice, under other names
            shards = [f for f in shards if f.startswith("model-")]
        config, W = json.loads(fetch(at + "config.json", token)), {}
        for f in shards:
            W.update(header(lambda a, b: fetch(at + f, token, (a, b))))
        return config, W
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise Cant(f"wicktrim: Hugging Face won't show {name}. Either the name is wrong, or its maker asks you to accept terms first: open {HUB}/{name}, accept them, and set HF_TOKEN to your own token.")
        raise Cant(f"wicktrim: Hugging Face has no model {name}" if e.code == 404 else f"wicktrim: Hugging Face answered {e.code} for {name}. Try again later.")
    except OSError as e:
        raise Cant(f"wicktrim: couldn't reach Hugging Face ({e})")


def known_designs(text):
    """the designs that llama.cpp's converter can turn into a GGUF, from its own list"""
    m = re.search(r"TEXT_MODEL_MAP[^{]*\{(.*?)\n\}", text, re.S)
    return set(re.findall(r'^\s*"([^"]+)":', m[1], re.M)) if m else set()


def pytorch_knows(kind):
    """None if transformers isn't installed to ask"""
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    except ImportError:
        return None
    return kind in CONFIG_MAPPING_NAMES or kind in OWN


def is_tied(config):
    """is the output layer the word embeddings? Some makers put it in their files all the same (Qwen3 0.6B)"""
    return config.get("tie_word_embeddings", (config.get("text_config") or {}).get("tie_word_embeddings", False))


def parts(config, W):
    """{part: row width}: what a run would squeeze, about. In a GGUF the experts of a layer are one part, and an output layer that is a copy of the word
    embeddings is not there"""
    tied = is_tied(config)
    out = {}
    for n, (kind, shape) in W.items():
        shape = [x for x in shape if x > 1]
        if kind not in FLOAT or len(shape) < 2 or not n.endswith((".weight", "_proj", "_experts")) or KEPT.search(n) or "norm" in n or n.endswith((".mlp.gate.weight", ".gate.weight")) or tied and n.startswith("lm_head"):
            continue
        out[re.sub(r"\.experts\.\d+\.", ".experts.", n)] = shape[-1] if len(shape) < 4 else prod(shape[1:])
    return out


def look(config, W, designs, knows=pytorch_knows):
    """everything a run needs to know about a model. designs: known_designs()"""
    kind = config.get("model_type", "?")
    names = [x for c in (config, config.get("text_config") or {}) for x in (c.get("architectures") or [])[:1]]   # a model that can see may name its text part apart
    design = names[0] if names else "?"
    weights = sum(prod(s) for n, (_, s) in W.items() if not (is_tied(config) and n.startswith("lm_head")))   # those that a GGUF holds
    size = sum(prod(s) * FLOAT[t] for t, s in W.values() if t in FLOAT)
    P = parts(config, W)
    eye = any(k in config for k in SIGHT) or any(LOOKS.search(n) for n in W)
    tests = sum(len(row_fits(w, TYPES.split())) for w in P.values())
    no, odd = [], [t for t in {t for t, _ in W.values()} if t not in FLOAT]
    if not designs & set(names):
        no.append(f"llama.cpp can't convert this design yet ({design})")
    if knows(kind) is False:
        no.append(f"PyTorch's transformers library doesn't know this model type yet ({kind})")
    if "quantization_config" in config or not size or [t for t in odd if t not in ("I64", "I32", "BOOL", "U8")]:
        no.append("its weights are squeezed already. Give the original model that it was made from")
    first = [n for n in ("audio_config", "video_config") if n in config]
    return {"design": design, "type": kind, "weights": weights, "bytes": size, "parts": len(P), "tests": tests, "readings": tests * (len(TEXTS) + eye), "experts": any(".experts" in n for n in P), "sees": eye,
            "hears": bool(first), "card": 1.25 * size, "ram": 2.5 * size, "disk": 7 * size + SPARE, "no": no}


def default_size(weights):
    """no size was asked for: 4 bits if that fits a 16 GB card, else the closest file that does. A model too big for that at 2 bits gets 3 bits"""
    if weights * 4.6 / 8 <= CARD:
        return "4"
    return f"{CARD / 1e9:.0f}GB" if weights * 2.4 / 8 <= CARD else "3"


def rentals(info, hours=None, fetch=get):
    """Hugging Face's own machines that are big enough, one card before several, then cheapest first: [(name, dollars an hour, graphics memory in GB)]"""
    gb = lambda s: float(s.split()[0]) if s else 0.0
    out = []
    for h in json.loads(fetch(HUB + "/api/jobs/hardware")):
        card = h["accelerator"] or {}
        if card.get("manufacturer") == "Nvidia" and gb(card["vram"]) * 1e9 >= info["card"] and gb(h["ephemeralStorage"]) * 1e9 >= info["disk"]:
            out.append((int(card["quantity"]) > 1, 60 * h["unitCostUSD"], h["name"], gb(card["vram"])))
    return [(n, price, mem) for _, price, n, mem in sorted(out)]   # one card first: the fast reader works on one


def words(info, name, size, machines=()):
    """what the person reads"""
    b = lambda x: f"{x / 1e9:.3g} GB"
    L = [f"{name}: {info['weights'] / 1e9:.3g} billion weights, {b(info['bytes'])} to download"]
    if info["no"]:
        return L + ["WickTrim can't work on it today:"] + [f"  - {x}" for x in info["no"]]
    L += [f"  About {info['parts']:,} parts to test alone at every size: {info['tests']:,} tests, {info['readings']:,} readings on {'pictures and ' * info['sees']}{len(TEXTS)} kinds of text",
          f"  Graphics memory: {b(info['card'])} or more, over all cards together. Without a card: {b(info['ram'])} of main memory, and much more time",
          f"  Disk: {b(info['disk'])}",
          f"  File size, unless you give another: {'4 bits, which fits a 16 GB card' if size == '4' else size + ', which fits a 16 GB card' if size.endswith('GB') else size + ' bits. No file of this model fits a 16 GB card'}"]
    if info["experts"]:
        L.append("  It has experts. Those go through the slow reader, and no whole model with experts has finished yet")
    if info["sees"]:
        L.append("  It can see, so its picture reader is tested too. No full-size model that sees has finished yet")
    if info["hears"]:
        L.append("  It takes sound or video. That part isn't tested, and no file is made for it")
    if machines:
        n, price, mem = machines[0]
        L.append(f"  A Hugging Face machine that is big enough: {n}, {mem:.0f} GB, ${price:.2f} an hour")
    L.append("  How long it takes is not known before the first real tests. The run says it then, and stops there if it is over your --max-hours")
    return L


def room(info, cards, ram=None, disk=None):
    """why this computer can't do it, or []. cards: bytes of memory of each; ram, disk: bytes, None if not known"""
    out, gb = [], lambda x: f"{x / 1e9:.0f} GB"
    if cards and sum(cards) < info["card"]:
        out.append(f"it needs {gb(info['card'])} of graphics memory, and this computer has {gb(sum(cards))}")
    if not cards and ram is not None and ram < info["ram"]:
        out.append(f"without a graphics card it needs {gb(info['ram'])} of main memory, and this computer has {gb(ram)}")
    if disk is not None and disk < info["disk"]:
        out.append(f"it needs {gb(info['disk'])} of free disk, and there is {gb(disk)}")
    return out


def cards_here():
    """[bytes of memory of each NVIDIA card], asked of its driver: PyTorch may not be installed yet"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(x) * 2 ** 20 for x in r.stdout.split()] if r.returncode == 0 and re.fullmatch(r"[\d\s]+", r.stdout) else []


def model(name, llama=None, token=None, fetch=get):
    """look() of a folder or a Hugging Face name. llama: a llama.cpp folder, whose own list of designs is then used"""
    if os.path.isdir(name):
        config, W = of_folder(name)
    elif re.fullmatch(r"[\w.-]+/[\w.-]+", name):
        config, W = of_hub(name, token, fetch)
    else:
        raise Cant(f"wicktrim: '{name}' is no folder and no Hugging Face name. A name looks like Qwen/Qwen3-0.6B.")
    own = os.path.join(llama or "", "conversion", "__init__.py")
    if llama and os.path.isfile(own):
        with open(own, encoding="utf-8") as f:
            designs = known_designs(f.read())
    else:
        designs = known_designs(fetch(CONVERTS).decode())
    if not designs:
        raise Cant("wicktrim: llama.cpp's list of designs couldn't be read, so nothing can be said about this model")
    return look(config, W, designs)
