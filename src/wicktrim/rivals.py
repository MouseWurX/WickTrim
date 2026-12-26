"""--beat find: other makers' GGUF files of the same model and size, looked up on Hugging Face. They go to `make` as if you had named them with --beat, so its
own checks of model and size still decide."""
import json
import os
import re
import shutil
import urllib.parse

from . import net
from .gate import digest
from .look import HUB, get
from .llama import parse_size

MOST = 3          # files to beat, one from each maker
NEAR = 0.05       # how far their size may be from the one asked for. A size in GB is a limit: then only under it
FAR = 0.15        # how far a file of the type asked for may be from what its bits foretell
SAME = 0.009      # and from each other: `make` wants 1%
WORDS = re.compile(r"gguf|i1|imatrix|gsq|rco|quants?|quantized|ud|(i?q|tq|mxfp|bf|f)\d.*|k|m|s|l|xl|xs|xxs|\d", re.I)   # what a maker adds to a model's name without changing the model
# bits a weight of llama.cpp's own recipes, about, to know which files to look at
BITS = {"IQ2_XXS": 2.4, "IQ2_XS": 2.6, "IQ2_S": 2.7, "IQ2_M": 2.9, "IQ3_XXS": 3.3, "IQ3_XS": 3.5, "IQ3_S": 3.6, "IQ3_M": 3.8, "IQ4_XS": 4.5, "Q4_K_S": 4.7, "Q4_K_M": 4.9, "Q5_K_S": 5.6, "Q5_K_M": 5.8, "Q6_K": 6.6}


def same_model(repo, model):
    """is this page the same model, by its name? Many fine-tunes are listed as if they were only squeezed, and a win over one of those says nothing"""
    base, maker = model.split("/")[1].lower(), model.split("/")[0].lower()
    name = repo.split("/")[1].lower()
    name = name.removeprefix(maker + "_").removeprefix(maker + "-") if not base.startswith(maker) or name.startswith(maker + "_") else name
    if not name.startswith(base):
        return False
    rest = name[len(base):]
    return not rest or rest[0] in "-_." and all(WORDS.fullmatch(w) for w in re.split(r"[-_.]", rest) if w)


def size_of(files, goal, kind):
    """the size to look at: that of the others' own files of this type, if there are any. The smallest, because some makers store the word embeddings twice"""
    named = [f[3] for f in files if re.search(rf"(^|[-_.]){kind}[-_.]", f[2], re.I) and abs(f[3] / goal - 1) <= FAR]
    return min(named, default=goal)


def pick(files, goal, most_bytes=None):
    """files: [(repo, downloads, name, bytes)], the most downloaded page first. -> up to MOST of them, one a maker, all within 1% of each other: the group with
    the most makers, then the one closest to the size asked for"""
    low, high = goal * (1 - NEAR), most_bytes or goal * (1 + NEAR)
    files = [f for f in files if low <= f[3] <= high]
    best = []
    for smallest in sorted({f[3] for f in files}):
        group, makers = [], set()
        for f in sorted((f for f in files if smallest <= f[3] <= smallest * (1 + SAME)), key=lambda f: -f[1]):
            if f[0].split("/")[0] not in makers and len(group) < MOST:
                makers.add(f[0].split("/")[0])
                group.append(f)
        if (len(group), -abs(smallest - goal)) > (len(best), -abs(min((b[3] for b in best), default=0) - goal)):
            best = group
    return best


def listed(model, token=None, fetch=get, pages=20):
    """[(repo, downloads, name, bytes)] of the GGUF files of other makers' pages"""
    q = urllib.parse.urlencode([("filter", f"base_model:quantized:{model}"), ("filter", "gguf"), ("sort", "downloads"), ("direction", "-1"), ("limit", "60")])
    out = []
    for m in [m for m in json.loads(fetch(f"{HUB}/api/models?{q}", token)) if same_model(m["id"], model) and "wicktrim" not in m["id"].lower()][:pages]:
        for f in json.loads(fetch(f"{HUB}/api/models/{m['id']}/tree/main?recursive=true", token)):
            n = f["path"]
            if n.lower().endswith(".gguf") and not re.search(r"-\d{5}-of-\d{5}|mmproj|imatrix|mtp|draft", n, re.I):
                out.append((m["id"], m.get("downloads", 0), n, f["size"]))
    return out


def find(model, size, weights, work, token=None, fetch=get, say=print, download=None):
    """[paths] of files to beat, or [] if there are none. What was picked is written down: a run that goes on has to have the same rivals"""
    note = os.path.join(work, "rivals.json")
    if os.path.isfile(note):
        with open(note, encoding="utf-8") as f:
            picked = json.load(f)
    else:
        kind, most = parse_size(size)
        files = listed(model, token, fetch)
        picked = [[r, n] for r, _, n, _ in pick(files, most or size_of(files, weights * BITS[kind] / 8, kind), most)]
        os.makedirs(work, exist_ok=True)
        with open(note, "w", encoding="utf-8") as f:
            json.dump(picked, f)
    if not picked:
        say("no other maker has a file of this model near this size, so only llama.cpp's own files are there to beat")
        return []
    say("files to beat: " + ", ".join(f"{r}/{n}" for r, n in picked))
    if download is None:
        from huggingface_hub import hf_hub_download
        download = lambda r, n, to: net.again(lambda: hf_hub_download(r, n, local_dir=to, token=token), n, say)
    seen, out = {}, []
    for r, n in picked:
        f = with_maker(download(r, n, os.path.join(work, "rivals", r.replace("/", "--"))), r.split("/")[0])
        what = digest([f])
        if what in seen:   # a copy of another page's file: a win over both is one win
            say(f"{r}'s file is a copy of {seen[what]}'s, so it is not tested again")
        else:
            seen[what] = r
            out.append(f)
    return out


def with_maker(path, maker):
    """the same file under a name with its maker in it: many makers call theirs the same, and reports and checks go by the name"""
    to = os.path.join(os.path.dirname(path), f"{maker}--{os.path.basename(path)}")
    if not os.path.isfile(to):
        try:
            os.link(path, to)
        except OSError:   # a network drive may have no links
            shutil.copyfile(path, to)
    return to
