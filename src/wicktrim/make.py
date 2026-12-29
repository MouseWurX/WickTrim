"""wicktrim make: from a Hugging Face model to one plain GGUF and a report. Every step leaves its result in OUT/work, so a
stopped run goes on where it was."""
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from math import prod

from . import core, disk, measure, net, pictures, report, text
from .limit import Limit
from .gate import ROUNDS, Gate, Stopped, plain, reasons
from .scripts import part_sweep
from .scripts.bits_pick import clean_ladder
from .scripts.cores import cores, free as free_memory, memory as ram
from .look import COPIES
from .llama import Llama, STOCK, parse_size, pattern, planned, tensors


# every step, in order: a window shows them all before the first one starts
STEPS = ("get the model", "convert to GGUF", "8-bit copy", "text to read", "measure what matters", "importance matrix", "importance matrix of the picture reader", "check the importance matrix",
         "test every part at every size", "stock file", "check that the tests add up",
         "llama.cpp's own planner at the same size", "plan and write", "check that the plan wins", "better rounding", "finish the file", "finish the picture reader", "test against the others")


FOREIGN = 25   # perplexity. Hy4.1 flash reads raw Wikipedia at 32, and 6 inside a chat turn: every small change moved its odds there, and the parts didn't add up
SECOND = 3.0   # bits a weight. Under it parts are tested a second time, from inside the plan (at 3.1 bits and up that gained nothing), and where the parts
#                don't add up, the plan has to beat every file of its size as a whole model instead (docs/studies.md, 56)
APART = 0.25   # how much worse a plan from half of the test text may be on the other half before the report warns
# (words a piece, pieces) of the texts every part is tested on: many short pieces, because one odd passage can hold most of a text's error. Answers to
# prompts need room for the prompt, and chats with tool calls for the list of functions, which doesn't count. Then what plans and finished files are scored on
PIECE, TALK, CALLS, JUDGE, PROBE = (384, 6), (768, 3), (768, 6), (2048, 32), (2048, 16)
# long chats: at the parts, then what plans and finished files are scored on. Only what the assistant says in the second half of a piece counts
FAR, FAR_JUDGE, FAR_PROBE = (4096, 2), (8192, 8), (8192, 4)
# for a model that can see: how many questions about pictures the parts are tested on, and the longest answer, in words, by what it is for
SEEN, SAY = 8, {"train": 128, "valid": 128, "test": 96}
EYE = part_sweep.PICTURES


class Steps:
    """what is done, keyed by everything that led to it: change a setting and the steps after it run again"""

    def __init__(self, work, say=print, tell=None):
        self.tell = tell or (lambda **_: None)
        self.path, self.say, self.key = os.path.join(work, "steps.json"), say, ""
        self.done = {}
        if os.path.isfile(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.done = json.load(f)

    def __call__(self, name, settings, outputs, fn, chain=True):
        key = hashlib.sha256(json.dumps([self.key, name, settings], sort_keys=True).encode()).hexdigest()[:16]
        if chain:
            self.key = key
        old = self.done.get(name)
        if old and old["key"] == key and all(os.path.exists(o) for o in outputs):
            self.say(f"{name}: done before")
            self.tell(step=name, state="done", seconds=old["seconds"])
            return old.get("result")
        self.say(f"{name} ...")
        self.tell(step=name, state="running")
        t = time.time()
        r = fn()
        if not disk.takes(os.path.dirname(self.path), 2 ** 26):   # not every program says so when a full disk cuts its file short
            raise SystemExit(f"wicktrim: no room on the disk is left after this step, so what it wrote can't be trusted: {name}")
        self.done[name] = {"key": key, "seconds": round(time.time() - t, 1), "result": r}
        with open(self.path + ".part", "w", encoding="utf-8") as f:
            json.dump(self.done, f, indent=1)
        os.replace(self.path + ".part", self.path)
        self.say(f"{name}: {time.time() - t:.0f} s")
        self.tell(step=name, state="done", seconds=self.done[name]["seconds"])
        return r


def to_round(types, eye=()):
    """has the plan anything that our rounding works on? The picture reader's parts keep ordinary rounding"""
    return any(t in ROUNDS for n, t in types.items() if n not in eye)


def keep_going(read, scores, say):
    """a reader that was killed, mostly for want of memory, starts again behind the tests it finished. One that finishes none is not tried again"""
    def finished():
        if not os.path.isfile(scores):
            return 0
        with open(scores, encoding="utf-8") as f:
            return sum(1 for _ in f)
    while True:
        n = finished()
        try:
            return read()
        except core.StepFailed:
            if finished() <= n:
                raise
            say("  the reader was stopped, by the computer or a fault. It goes on after the tests that are done")


def longest(hf):
    """how many words the model can read at once, as its own config has it"""
    with open(os.path.join(hf, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    return next((x["max_position_embeddings"] for x in (c, c.get("text_config") or {}, c.get("llm_config") or {}) if x.get("max_position_embeddings")), None)


def reach(size, most):
    """(words a piece, pieces) for a model that can't read that far: shorter pieces, as many more as it takes for the same number of words"""
    n, k = size
    while most and n > most:
        n, k = n // 2, k * 2
    return n, k


def together(need, room):
    """llama.cpp's reader keeps the full model's odds for each text in memory while it tests, over 1 GB a text. need: {text: bytes}. Returns the texts in
    groups that fit in the room there is, in their order. A text too big for it still gets a group of its own"""
    groups, left = [], 0
    for name, n in need.items():
        if not groups or n > left:
            groups.append([])
            left = room
        groups[-1].append(name)
        left -= n
    return groups


def same_words(sweep, now):
    """tests on other words, of another model or with another importance matrix say nothing about these: they go. now: {text: what its tests hang on}"""
    p, scores = os.path.join(sweep, "words.json"), os.path.join(sweep, "sweep.tsv")
    old = {}
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            old = json.load(f)
    keep = {n for n, h in now.items() if old.get(n) == h}
    for f in (scores, scores + ".pieces"):
        if os.path.isfile(f):
            with open(f, encoding="utf-8") as h:
                rows = h.readlines()
            with open(f + ".part", "w", encoding="utf-8") as h:
                h.writelines(x for x in rows if x.endswith("\n") and x.split("\t")[1:2] and x.split("\t")[1] in keep)
            os.replace(f + ".part", f)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(now, f)


def cards():
    """[memory in bytes of each graphics card PyTorch can use]"""
    import torch
    return [torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []


def lots(size, mem):
    """the cards in lots that each hold the whole model, as CUDA_VISIBLE_DEVICES wants them: one reader a lot. Tests don't hang on each other, so all lots read at once"""
    for n in range(1, len(mem) + 1):
        if all(fits(size, mem[i:i + n], None) for i in range(0, len(mem) - n + 1, n)):
            return [",".join(map(str, range(i, i + n))) for i in range(0, len(mem) - n + 1, n)]
    return []


def weight_bytes(folder):
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(folder, "*.safetensors")))


def get_model(model, work):
    if os.path.isdir(model):
        if not os.path.isfile(os.path.join(model, "config.json")):
            raise SystemExit(f"wicktrim: {model} has no config.json. Give a Hugging Face model folder (the original weights, not a GGUF).")
        return os.path.abspath(model)
    if model.lower().endswith(".gguf"):
        raise SystemExit("wicktrim: give the original Hugging Face model, not a GGUF. The statistics need a model PyTorch can run.")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", model):
        raise SystemExit(f"wicktrim: no folder {model}")
    from huggingface_hub import snapshot_download
    return net.again(lambda: snapshot_download(model, local_dir=os.path.join(work, "model"),
                                               allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "LICENSE*"]), "the model's download")


def fits(bytes_, mem, ram=None):
    """does the statistics pass fit? It holds the model in 16 bits and works beside it. No card: 32 bits in main memory"""
    return sum(mem) >= 1.25 * bytes_ if mem else ram is None or ram >= 2.5 * bytes_


def fits_exact(bytes_, mem):
    """is there room for a 32-bit copy, twice the size of the 16-bit one, and work beside it in every lot of cards that reads?"""
    return bool(at_once := lots(bytes_, mem)) and all(sum(mem[int(i)] for i in lot.split(",")) >= 2.5 * bytes_ + 2e9 for lot in at_once)


def make(a, say=print, tell=None):
    limit_of_time = Limit(getattr(a, "max_hours", None), getattr(a, "price", None))
    limit_of_time.watch()
    out, work = os.path.abspath(a.out), os.path.join(os.path.abspath(a.out), "work")
    os.makedirs(work, exist_ok=True)
    W = lambda *p: os.path.join(work, *p)
    want, limit = (None, to_beat(a.beat, a.beat_eye)) if a.beat else parse_size(a.size)   # a win over a file of another size says nothing
    ll = Llama(a.llama)
    if ll.missing():
        raise SystemExit(f"wicktrim: missing from {ll.root}: {', '.join(ll.missing())}. Run `wicktrim check` for help.")
    if ll.compiler_missing():   # asked for hours later, in the part tests
        raise SystemExit(f"wicktrim: {ll.compiler_missing()}")
    prompts = text.read_prompts(a.prompts) if a.prompts else []
    if prompts:
        ll["llama-server"]
    ctx, chunks, (tctx, tchunks), (_, pchunks) = 2048, 128, JUDGE, PROBE
    step, jobs = Steps(work, say, tell), cores()
    tell_all, warnings = step.tell, []

    def warn(what):
        warnings.append(what)
        say("warning: " + what)
        tell_all(warning=what)
    quant = lambda *x, log: core.run([ll["llama-quantize"], *x, jobs], W("logs", log + ".log"), ll.env())

    steps = lambda sees: [s for s in STEPS if ("planner" not in s or ll.has_planner()) and (sees or "picture reader" not in s)]
    step.tell(steps=steps(False))

    # the text first, and whether every kind is in it: that needs no model, and a run that would stop for it hours later stops here. Your own prompts don't change it
    kinds = text.every(a.text or W("text"))
    from .scripts import words   # needs numpy
    rough = {}
    for n in text.CHATS:
        with open(kinds[n]["train"], encoding="utf-8") as f:
            rough[n] = [words.by_hand(c) for c in json.load(f)]
    text.covered(text.learned(kinds, rough, chunks * ctx * 6)[2])

    # the model
    if not os.path.isdir((step.done.get("get the model") or {}).get("result") or ""):   # saved work that was carried to another machine without the model
        step.done.pop("get the model", None)
    hf = step("get the model", [a.model], [], lambda: get_model(a.model, work))
    mem, size = cards(), weight_bytes(hf)
    if not size:
        raise SystemExit(f"wicktrim: no .safetensors weights in {hf}")
    sees = part_sweep.sees(os.path.join(hf, "config.json"))   # then its picture reader is tested, planned and judged like the rest
    if sees and (gone := ll.eyes_missing()):
        raise SystemExit(f"wicktrim: this model can see, so its picture reader has to be tested too. {gone}")
    step.tell(steps=steps(sees))
    # all that has to be downloaded comes first: a line that is down for good ends the run here, and not after hours
    asked = pictures.every(a.text or W("text")) if sees else {}
    if a.beat_eye and not sees:
        raise SystemExit("wicktrim: --beat-eye, but this model's config names no part that looks at pictures")
    if not fits(size, mem, ram()):
        raise SystemExit(f"wicktrim: this model is {size / 1e9:.0f} GB and the statistics need about {size * (1.25 if mem else 2.5) / 1e9:.0f} GB of "
                         f"{'graphics' if mem else 'main'} memory; this computer has {(sum(mem) if mem else ram()) / 1e9:.0f} GB. Use a smaller model or a bigger computer.")
    if not step.done and not disk.takes(work, COPIES * size):
        warn(f"a run needs about {COPIES * size / 1e9:.0f} GB of free disk, and there is less in {work}")
    stem = re.sub(r"[^\w.-]", "-", os.path.basename(a.model.rstrip("/\\")))
    # llama.cpp multiplies a 16-bit file in 16 bits, inputs too: that alone moves a small model's odds more than many parts do (0.00005 to 0.00008 on Qwen3 0.6B).
    # So the full model is read from a 32-bit copy. On cards too small for that, the 16-bit file is multiplied in 32 bits (Llama.env)
    ref, frame = W("full.gguf"), W("q8.gguf")
    exact = ref if mem and not fits_exact(size, mem) else W("full-32.gguf")
    eye, exact_eye = (W("eye.gguf"), W("eye-32.gguf")) if sees else (None, None)   # the picture reader is a file of its own: llama.cpp calls it mmproj
    stock_eye = W("eye-q8.gguf") if sees else None   # goes with llama.cpp's own files: nearly as good as 16 bits at half the size, so the harder one to beat
    pair = lambda f, e: os.path.getsize(f) + (os.path.getsize(e) if sees else 0)   # what a file weighs: the model and its picture reader

    def convert():
        first, once = W("converted.gguf"), False
        for to, kind in [(ref, "bf16"), (exact, "f32")][:1 if exact == ref else 2]:
            core.run([sys.executable, ll.converter, hf, "--outtype", kind, "--outfile", first], W("logs", f"convert-{kind}.log"), ll.env())
            once = core.python("gguf_mix.py", [first, to, "--one-output"], W("logs", "one-output.log"), ll.env(), ok=(0, 4)) == 0
            if not once:
                os.replace(first, to)
        if once:
            os.remove(first)
            say("  its output layer is a copy of its word embeddings: the file holds them once")
        for to, kind in [(eye, "bf16"), (exact_eye, "f32")] if sees else []:
            core.run([sys.executable, ll.converter, hf, "--mmproj", "--outtype", kind, "--outfile", to], W("logs", f"convert-eye-{kind}.log"), ll.env())
            if not os.path.isfile(to):
                raise core.StepFailed(f"wicktrim: this model can see, but llama.cpp's converter wrote no picture reader for it. See {W('logs', f'convert-eye-{kind}.log')}")
    step("convert to GGUF", ["one output"] + ["picture reader"] * sees, [ref, exact] + [eye, exact_eye] * sees, convert)
    if sees:
        say(f"  this model can see. Its picture reader ({os.path.getsize(eye) / 1e9:.2f} GB in 16 bits) is tested and planned too, and sizes are of both files together")
    if a.beat and getattr(a, "found_near", None):   # looked up, not named by you: one that turns out to be another model is left out and doesn't end the run
        a.beat = only_of(tensors(ref), a.beat, say)
        want, limit = (None, to_beat(a.beat)) if a.beat else parse_size(a.found_near)
    if a.beat:
        say(f"size: that of {', '.join(map(os.path.basename, a.beat))}, {limit / 1e9:.3g} GB")
        for f in a.beat:
            if why := not_of(tensors(ref), tensors(f)):
                raise SystemExit(f"wicktrim: {f} is not a file of this model: {why}")
    for e in a.beat_eye or []:
        if why := not_of(tensors(eye), tensors(e), r"v\.blk\.\d+\."):
            raise SystemExit(f"wicktrim: {e} is not a picture reader of this model: {why}")
    def eighth():
        quant(ref, frame, "Q8_0", log="q8")
        if sees:
            quant(eye, stock_eye, "Q8_0", log="q8-eye")
    step("8-bit copy", [], [frame] + [stock_eye] * sees, eighth)

    # the text
    looks = lambda n: W("looks", n + ".looks")
    read, spans, held, cut = W("read.txt"), W("read.spans.json"), W("held-back.json"), lambda n: W("words", n + ".words")
    made_by = [sha256(core.script(x))[:12] for x in ("part_sweep.cpp", "part_sweep.py", "part_read.py", "words.py")]   # a newer WickTrim builds its own reader and prices; finished tests are kept
    reader = ll.reader = W("part_sweep-" + made_by[0] + "-eyes" * sees)
    part = lambda what, *x, ok=(0,): core.python("part_sweep.py", [what, *x], W("logs", f"sweep-{what}.log"), ll.env(), ok=ok)

    prose = [n for n in kinds if n not in text.CHATS]   # chats are written by the model's template already

    def perplexity(log):
        with open(W("logs", log), encoding="utf-8") as f:
            return {n: float(p) for n, p in re.findall(r"own perplexity on ([\w-]+): ([\d.]+)", f.read())}

    def chat_turn():
        """the turn that the texts are read in, or None: a chat model's own, unless it reads plain text better outside of it"""
        core.python("words.py", ["turn", "--model", hf, "--out", W("turn.json")], W("logs", "turn.log"), ll.env())
        with open(W("turn.json"), encoding="utf-8") as f:
            turn = json.load(f)
        if turn:
            for how, x in (("raw", []), ("turn", ["--turn", W("turn.json")])):
                core.python("words.py", ["cut", "--model", hf, "--out", W("words", how), *x, *(f"{n}={kinds[n]['valid']}:{PIECE[0]}:{PIECE[1]}" for n in prose)], W("logs", f"words-{how}.log"), ll.env())
            core.run([reader, "--ref", exact, "--threads", jobs, *(x for how in ("raw", "turn") for n in prose for x in ("--words", f"{n}-{how}={W('words', how, n + '.words')}"))], W("logs", "turn-or-raw.log"), ll.env("llama-perplexity"))
            p = perplexity("turn-or-raw.log")
            say("  the full model's perplexity on plain text, and inside its own chat turn: " + ", ".join(f"{n} {p[n + '-raw']} and {p[n + '-turn']}" for n in prose))
            if prod(p[n + "-turn"] / p[n + "-raw"] for n in prose) > 1.1 ** len(prose):
                turn = None
        return turn

    if not os.path.isfile(reader):   # not a step's output: work that was carried to another machine may come without it
        part("build", "--llama", ll.root, "--bin", os.path.dirname(ll["llama-perplexity"]), "--out", reader, *["--pictures"] * sees)

    def make_text():
        shutil.rmtree(W("words"), ignore_errors=True)
        turn, chats = chat_turn(), {}
        for n in text.CHATS:
            core.python("words.py", ["chats", "--model", hf, "--out", W(n + "-chats.json"), kinds[n]["train"]], W("logs", "chats.log"), ll.env())
            with open(W(n + "-chats.json"), encoding="utf-8") as f:
                chats[n] = json.load(f)
        use, back = text.split_prompts(prompts)
        pairs, kept = [], []
        if prompts:
            with text.Server(ll["llama-server"], frame, W("logs", "server.log"), ll.env("llama-server")) as s:
                pairs, kept = text.answers(s, use, say=say), text.answers(s, back, say=say)
        t, sp, had = text.learned(kinds, chats, chunks * ctx * 6, pairs, turn)
        say("  kinds of text that it learns from: " + ", ".join(f"{text.KINDS[n]} {x:.0%}" for n, x in had.items()))
        text.covered(had)
        with open(read, "w", encoding="utf-8", newline="") as f:
            f.write(t)
        with open(spans, "w", encoding="utf-8") as f:
            json.dump({"spans": sp}, f)
        after = turn["after"] if turn else "\n\n"
        for path, p in ((W("yours.json"), pairs), (held, kept)):
            with open(path, "w", encoding="utf-8") as f:
                json.dump([[q, x + after] for q, x in p], f)
        # the words that every score is made on, cut once: the parts, the whole plans and the finished files see the same ones
        at = lambda name, path, size: f"{name}={path}:{size[0]}:{size[1]}"
        long = lambda p: sum(len(q) + len(x) for q, x in p) // 3   # about 3 to 4 letters a word piece
        sizes = {n: ((CALLS if n == "tools" else PIECE), PROBE, JUDGE) for n in kinds}
        sizes["long"] = [reach(x, longest(hf)) for x in (FAR, FAR_PROBE, FAR_JUDGE)]
        core.python("words.py", ["cut", "--model", hf, "--out", W("words"), *(["--turn", W("turn.json")] if turn else []),
                                 *(at(f"{n}-{s}", t[s if s == "test" else "valid"], size) for n, t in kinds.items() for s, size in zip(("parts", "probe", "test"), sizes[n])),
                                 *([at("yours-parts", W("yours.json"), TALK)] if long(pairs) > 2 * TALK[0] else []),
                                 *([at("yours-test", held, JUDGE)] if long(kept) > 5 * tctx else [])], W("logs", "words.log"), ll.env())
        # the model's own answers to questions about pictures. The parts are tested on the first few of those that the rounding is checked on
        for part_of, L in asked.items():
            os.makedirs(W("looks"), exist_ok=True)
            with open(W("looks", part_of + ".json"), "w", encoding="utf-8") as f:
                json.dump(L, f)
            core.python("words.py", ["ask", "--model", hf, "--out", looks(part_of + "-asked"), W("looks", part_of + ".json")], W("logs", "ask.log"), ll.env())
            core.run([reader, "--ref", exact, "--mmproj", exact_eye, "--pictures", f"{EYE}={looks(part_of + '-asked')}", "--answer", looks(part_of), "--most", SAY[part_of], "--threads", jobs], W("logs", f"answer-{part_of}.log"), ll.env("llama-perplexity"))
            got = words.load_looks(looks(part_of))
            if len(got) < 0.75 * len(L):
                raise SystemExit(f"wicktrim: the full model has an answer to only {len(got)} of {len(L)} questions about pictures, so nothing can be measured on them")
            if part_of == "valid":
                words.save_looks(looks("parts"), got[:SEEN])
        return {"answers": len(pairs), "holdback": len(kept), "turn": bool(turn)}

    told = step("text to read", [prompts, list(kinds), sha256(text.__file__)[:12], made_by[0], made_by[3]] + [asked, SEEN, SAY] * sees, [read, spans, held, *(cut(n + "-test") for n in kinds), *(looks(n) for n in (*asked, *["parts"] * sees))], make_text)
    parted = {n: cut(n + "-parts") for n in (*kinds, "yours") if os.path.isfile(cut(n + "-parts"))}

    # the statistics: what goes into each weight, for the rounding. Prices come from the tests below, not from these
    frame_t = tensors(frame)
    every = [n for n, (t, _, sh) in frame_t.items() if t == "Q8_0" and re.match(r"blk\.\d+\..+\.weight$", n)]
    around = [n for n, (t, _, sh) in frame_t.items() if t == "Q8_0" and re.match(r"(?!blk\.)(?!.*_embd).+\.weight$", n)]   # the output layer, and what stands around a loop
    beside = "".join(f"|^{re.escape(n)}$" for n in around)
    hess, im, eye_im = W("stats"), W("imatrix.gguf"), W("eye-imatrix.gguf")

    def stats():
        shutil.rmtree(hess, ignore_errors=True)
        core.python("hess_hf.py", ["--model", hf, "--text", read, "--spans", spans, "--out", hess, "--chunks", chunks, "--ctx", ctx, "--devices", max(1, len(mem)),
                                   "--match-gguf", ref, "--only", pattern(every) + beside, "--no-out"], W("logs", "stats.log"), ll.env())
    step("measure what matters", around, [hess], stats)
    step("importance matrix", ["output layer"], [im], lambda: core.run([ll["llama-imatrix"], "-m", frame, "-f", read, "-c", ctx, "--chunks", chunks, "--parse-special", "--process-output", "-o", im], W("logs", "imatrix.log"), ll.env("llama-imatrix")))
    if sees:   # llama-imatrix doesn't look at pictures
        step("importance matrix of the picture reader", [], [eye_im], lambda: core.run([reader, "--ref", exact, "--mmproj", exact_eye, "--pictures", f"{EYE}={looks('train')}", "--eye-sums", eye_im, "--threads", jobs], W("logs", "eye-imatrix.log"), ll.env("llama-perplexity")))
    have = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(glob.escape(hess), "*.pt"))}
    names = planned(frame_t, have)
    if not names:
        raise SystemExit("wicktrim: no weight of this model could be matched to its GGUF. This architecture is not supported yet.")

    # weights the importance matrix never saw keep a safe type, and the planner leaves them alone
    def gaps():
        core.python("imatrix_gaps.py", ["--model", ref, "--imatrix", im, "--partial-ok", pattern(names)], W("logs", "gaps.log"), ll.env())
        with open(W("logs", "gaps.log"), encoding="utf-8") as f:
            ls = f.read().split("\n")
        return [ls[i + 1] for i, l in enumerate(ls[:-1]) if l == "--tensor-type"]
    gap = step("check the importance matrix", [], [], gaps)
    G = [x for g in gap for x in ("--tensor-type", g)]
    unseen = {g.rsplit("$=", 1)[0].lstrip("^").replace("\\.", ".") for g in gap}
    names = [n for n in names if n not in unseen]
    if not names:
        raise SystemExit("wicktrim: this model has no weights left to plan")

    # a size that can't be made is said before the long part
    if limit:
        room = limit - (os.path.getsize(stock_eye) if sees else 0)
        if room <= 0:
            raise SystemExit(f"wicktrim: the picture reader alone is {os.path.getsize(stock_eye) / 1e9:.2f} GB in 8 bits, more than the {limit / 1e9:.2f} GB asked for")
        want = pick_stock(lambda t: dry_size(ll, [*G, "--imatrix", im], ref, t, W("logs", f"size-{t}.log")), room)
    if not a.beat:
        say(f"size: the bytes of llama.cpp's own {want} file" + " with its picture reader in 8 bits" * sees)

    # every part of the model, alone, at every size it can be written in. There is no shorter way: scripts/part_sweep.py counts the tests again before
    # anything is planned or rounded
    sweep, prices = W("sweep"), W("prices.tsv")
    at_once = lots(size, mem)
    if len(at_once) > 1:
        say(f"  {len(at_once)} readers at once, on {len(mem)} graphics cards")
    given = ["--ref", ref, "--imatrix", im, "--dir", sweep]
    texts_in = [x for n, f in parted.items() for x in ("--words", f"{n}={f}")]
    vocab = tensors(ref)["token_embd.weight"][2][1]
    from .scripts import words   # needs numpy
    odds = {n: 4 * vocab * int(words.load(f)[1].sum()) for n, f in parted.items()}   # bytes of the full model's odds, a number a word of its vocabulary

    def read_arms(arms, to, log, step_name, fast=False, on_pictures=False, inside=None):
        told, rounds_left = [0], [0]
        eyes = ["--mmproj", exact_eye, "--eye-imatrix", eye_im, "--pictures", f"{EYE}={looks('parts')}"]

        def look():
            done, of, left = sweep_progress(W("logs", log))
            if of:
                if step_name == "test every part at every size" and not log.startswith("sweep-agree") and (what := limit_of_time.forecast(done, left, rounds_left[0], left * of / max(1, of - done))):
                    say("  " + what)
                    tell_all(step=step_name, note=what)
                tell_all(step=step_name, note=f"{done:,} of {of:,} tests, about {hours(left)} left")
                if done * 10 // of > told[0]:
                    told[0] = done * 10 // of
                    say(f"  {done:,} of {of:,} tests, about {hours(left)} left")
        def spread(cmd):   # over all cards, if there are several
            own = ["--arms", arms, "--out", to, "--threads", jobs]
            if len(at_once) < 2:
                return [*cmd, *own]
            if os.path.isfile(to + ".made.json"):   # what the finished tests hang on is asked in same_words
                os.remove(to + ".made.json")
            return [sys.executable, core.script("side_by_side.py"), "run", "--cards", ";".join(at_once), *own, "--", *cmd]
        if fast:
            return core.run(spread([sys.executable, core.script("part_read.py"), "--model", hf, "--ref", ref, "--imatrix", im, "--ggml", os.path.dirname(ll["llama-perplexity"]), *texts_in, *(["--plan", inside] if inside else [])]),
                            W("logs", log), ll.env(), ok=(0, 4), look=look) == 0
        # the reader also needs the odds of a whole piece, twice, and, without a card, the model. A third stays free for the rest
        spare, longest = free_memory(), max(words.load(f)[0].shape[1] for f in parted.values())
        room = float("inf") if spare is None else 0.67 * spare / max(1, len(at_once)) - 8 * vocab * longest - (0 if mem else os.path.getsize(exact))
        groups, logs = [[EYE]] if on_pictures else together(odds, room), []
        while groups:   # scores are kept by test and text, so each round adds its own
            names, told[0], rounds_left[0] = groups[0], 0, len(groups) - 1
            if len(names) < len(parted) and names != [EYE]:
                say(f"  memory for {len(names)} of the {len(parted)} texts at a time. Now: {', '.join(names)}")
            try:
                core.run(spread([reader, "--ref", exact, "--imatrix", im, "--cache", os.path.join(sweep, "cache"), "--noise",
                                 *(eyes if names == [EYE] else [x for n in names for x in ("--words", f"{n}={parted[n]}")])]), W("logs", log), ll.env("llama-perplexity"), look=look)
            except core.StepFailed as e:
                if not re.search(r"\(exit -?9\)", str(e)) or len(names) == 1:   # the system stopped it, mostly for want of memory
                    raise
                half = (len(names) + 1) // 2
                groups[:1] = [names[:half], names[half:]]
                continue
            with open(W("logs", log), encoding="utf-8") as f:
                logs.append(f.read())
            groups.pop(0)
        with open(W("logs", log), "w", encoding="utf-8") as f:
            f.writelines(logs)

    def read_plans(arms, to, log, step_name):
        """whole layouts, on every text, and on pictures if the model can see"""
        read_arms(arms, to, log, step_name)
        if sees:
            read_arms(arms, to, "pictures-" + log, step_name, on_pictures=True)

    few, again, same_as = (os.path.join(sweep, x) for x in ("agree-arms.tsv", "agree.tsv", "agree.txt"))
    now = " ".join([*made_by, *(sha256(f) for f in parted.values())])

    def checked():
        """the fast reader's first tests came out the same in llama.cpp itself"""
        return os.path.isfile(same_as) and open(same_as).read() == now

    def quickly(arms, scores, name):
        """the fast reader, once it is checked. False: this model needs the other reader for all of the tests"""

        def fast(which):
            if keep_going(lambda: read_arms(which, scores, "sweep.log", name, fast=True), scores, say):
                return True
            with open(W("logs", "sweep.log"), encoding="utf-8") as f:
                say("  " + f.read().strip().split("\n")[-1])
            return False
        try:
            if not checked():   # asked before the long part, not after it
                with open(arms, encoding="utf-8") as f, open(few, "w", encoding="utf-8") as g:
                    g.writelines(f.readlines()[:8])   # the list is in a mixed order
                if os.path.isfile(again):
                    os.remove(again)
                say("  the first 8 tests, by the fast reader and by llama.cpp itself")
                if not fast(few):
                    return False
                read_arms(few, again, "sweep-agree.log", name)
                if part("agree", "--dir", sweep, ok=(0, 3)) == 0:
                    with open(same_as, "w") as f:
                        f.write(now)
            if checked():
                return fast(arms)
            why = "its scores are not llama.cpp's"
        except core.StepFailed as e:
            why = str(e)
        if checked():   # its scores are good, but it was stopped before a single new one, mostly for want of memory
            warn(f"the fast reader stopped ({why}). llama.cpp's own reads the tests that are left, which takes longer")
            return False
        warn(f"the fast reader could not be used ({why}). llama.cpp's own reads every test instead, which takes longer")
        for f in glob.glob(glob.escape(scores) + "*"):
            os.replace(f, f.replace("sweep.tsv", "sweep-fast.tsv"))
        return False

    def again_from(arms, scores, plan):
        """the second round: tests inside this plan, by the reader that did the first"""
        log = "sweep-near-tests.log"
        try:
            fast = checked() and keep_going(lambda: read_arms(arms, scores, log, "plan and write", fast=True, inside=plan), scores, say)
        except core.StepFailed as e:
            fast = False
            warn(f"the fast reader stopped in the second round ({e}). llama.cpp's own reads the tests that are left, which takes longer")
        if not fast:
            read_arms(arms, scores, log, "plan and write")
        if sees:
            read_arms(arms, scores, "pictures-" + log, "plan and write", on_pictures=True)

    def test_parts():
        part("arms", *given, "--config", os.path.join(hf, "config.json"), *(["--eye", eye, "--eye-imatrix", eye_im] if sees else []), "--texts", *parted)
        arms, scores, name = os.path.join(sweep, "text-arms.tsv"), os.path.join(sweep, "sweep.tsv"), "test every part at every size"
        by = sha256(ref) + sha256(im)   # the importance matrix steers how a part is squeezed
        if mem:   # tests read on a card before it was told to multiply in 32 bits are a little too high
            by += "32-bit file" if exact != ref else "16-bit file in 32 bits"
        same_words(sweep, {**{n: sha256(f) + by for n, f in parted.items()}, **({EYE: sha256(looks("parts")) + by + sha256(eye) + sha256(eye_im)} if sees else {})})
        fast = quickly(arms, scores, name)
        if not fast:
            read_arms(arms, scores, "sweep.log", name)
        if sees:   # and all of them again on pictures, the picture reader's own parts with them
            say("  now on pictures, the parts of the picture reader too")
            read_arms(os.path.join(sweep, "arms.tsv"), scores, "sweep-pictures.log", name, on_pictures=True)
        part("prices", *given, "--out", prices)
        with open(W("logs", "sweep-prices.log"), encoding="utf-8") as f:
            count = [x for x in f.read().split("\n")[1:] if x and not x.startswith("part sweep")]
        return {"count": count, "perplexity": {**perplexity("sweep.log"), **(perplexity("sweep-pictures.log") if sees else {})}, "fast": fast}
    tested = step("test every part at every size", made_by, [prices], test_parts)
    say("\n".join(tested["count"]))
    foreign = [n for n, p in tested["perplexity"].items() if p > FOREIGN]   # answers about pictures are the model's own words: high there means that it can't see them
    if foreign:
        warn(f"the full model itself reads the {' and '.join(foreign)} text badly (perplexity over {FOREIGN}{', inside its own chat turn' if told['turn'] else ''}). Small models do. If its parts don't add up, the run stops before the plan")

    # the stock file of that size
    stock = os.path.join(out, f"{stem}-{want}.gguf")
    goal = [want, limit] if a.beat else [want]
    step("stock file", goal, [stock], lambda: quant("--imatrix", im, *G, ref, stock, want, log="stock"))
    files = {f"stock {want}": stock}
    eyes = {f"stock {want}": stock_eye}   # the picture reader that goes with each file
    # the bytes there are for weights: those of the file to beat or of the stock file, without the header
    their_eye = dict(zip(a.beat or [], a.beat_eye or [eye] * len(a.beat or [])))
    target = min(a.beat, key=lambda f: pair(f, their_eye[f])) if a.beat else stock
    goal_bytes = pair(target, their_eye.get(target, stock_eye))
    weights = sum(b for f in [stock] + [stock_eye] * sees for _, b, _ in tensors(f).values())
    budget = weights if not a.beat else limit - (pair(stock, stock_eye) - weights)

    # do the parts add up? Whole mixed layouts, squeezed as hard as this size and harder, against the sum of their parts
    def small():
        """under 3 bits a weight, where errors work on each other"""
        T = part_sweep.all_tensors(ref, sweep)
        return 8 * budget < SECOND * sum(T[n][0] * T[n][1] for n in price_table(prices))

    def add_up():
        mixes = []
        for name, types in mixed(price_table(prices), budget).items():
            f = os.path.join(sweep, name + ".lines")
            with open(f, "w", encoding="utf-8") as o:
                o.writelines(f"^{re.escape(n)}$={t.lower()}\n" for n, t in types.items())
            mixes += ["--mix", f"{name}={f}"]
        part("mixes", "--ref", ref, "--dir", sweep, *mixes)
        scores = os.path.join(sweep, "mixes-scores.tsv")
        if os.path.isfile(scores):   # another size's mixes have the same names
            os.remove(scores)
        read_plans(os.path.join(sweep, "mixes.tsv"), scores, "sweep-mixes.log", "check that the tests add up")
        if part("check", *given, "--prices", prices, *mixes, *["--small"] * small(), ok=(0, 3)):
            with open(W("logs", "sweep-check.log"), encoding="utf-8") as f:
                raise Stopped("Stopped before planning: the tests of single parts don't add up to what whole files score, so no plan can be trusted.\n" + f.read()[-1500:])
        with open(os.path.join(sweep, "check.json"), encoding="utf-8") as f:
            if json.load(f)["doubts"]:
                warn("the tests of single parts don't add up to what whole files score, as happens under 3 bits a weight. So a plan is only taken if its whole model is closer than every file it has to beat")
        return True
    step("check that the tests add up", goal, [], add_up)

    def rival():
        f = W("llamacpp-plan.gguf")
        core.run([ll["llama-quantize"], "--imatrix", im, *G, "--state-file", W("llamacpp.bpw_state"), "--target-size", goal_bytes - (os.path.getsize(stock_eye) if sees else 0), ref, f, jobs], W("logs", "llamacpp-plan.log"), ll.env())
        return True
    if ll.has_planner():
        step("llama.cpp's own planner at the same size", [], [W("llamacpp-plan.gguf")], rival)
        files["llama.cpp planner"], eyes["llama.cpp planner"] = W("llamacpp-plan.gguf"), stock_eye
    for f in a.beat or []:
        eyes[n := beat_name(f, files)] = their_eye[f] and os.path.abspath(their_eye[f])
        files[n] = os.path.abspath(f)
    same = {k: f for k, f in files.items() if abs(pair(f, eyes[k]) / goal_bytes - 1) <= 0.01}   # with a file to beat, the stock file can be smaller
    against = ", ".join(same)

    # the plan, and the file. Every part is in it, the output head and the embeddings too
    tf, plan, rounded, plan_eye = W("types.txt"), W("plan.gguf"), W("rounded.gguf"), W("plan-eye.gguf") if sees else None

    def do_plan():
        # from both tables, if there are two. Then every plan is read as a whole model, and the one that costs least there is taken, if it bears out its forecast
        tables = [x for x in (prices, prices + ".righted") if os.path.isfile(x)]
        lines = [W(f"types-{i}.txt") for i in range(1, len(tables) + 1)]
        # how far the files to beat drift on the words the parts were tested on. The planner has to stay under that on every text
        theirs, bars = os.path.join(sweep, "rivals.tsv"), os.path.join(sweep, "rivals-scores.tsv")
        part("rivals", *given, *(x for k, f in same.items() for x in ("--rival", k.replace("\t", " "), f, *([eyes[k]] if sees else []))))
        if os.path.isfile(bars):
            os.remove(bars)
        if os.path.getsize(theirs):
            read_plans(theirs, bars, "sweep-rivals.log", "plan and write")
        plan_of = lambda types: os.path.basename(types)[:-4].replace("types", "plan")   # types-1.txt holds plan-1

        def write_plan(table, to, *more):
            core.python("plain_plan.py", ["--ref", ref, "--imatrix", im, "--sweep", sweep, "--prices", table, "--budget-bytes", budget, "--out", to, "--report", W(plan_of(to) + ".json"),
                                          *(["--rivals", bars] if os.path.isfile(bars) else []), *more], W("logs", plan_of(to) + ".log"), ll.env())

        def choose():
            """every plan there is as a whole model"""
            named = [x for l in lines for x in ("--mix", f"{plan_of(l)}={l}")]
            part("mixes", "--ref", ref, "--dir", sweep, "--arms", "plans.tsv", *named)
            read_plans(os.path.join(sweep, "plans.tsv"), scores, "sweep-plans.log", "plan and write")
            if part("choose", *given, "--prices", *tables, *named, ok=(0, 3)):
                with open(W("logs", "sweep-choose.log"), encoding="utf-8") as f:
                    raise Stopped("Stopped before the slow part: the whole model, squeezed as planned, does not bear the plan out.\n" + f.read()[-1500:])
            with open(os.path.join(sweep, "chosen.json"), encoding="utf-8") as f:
                return json.load(f)
        for t, l in zip(tables, lines):
            write_plan(t, l)
        scores = os.path.join(sweep, "plans-scores.tsv")
        for f in (scores, scores + ".pieces"):
            if os.path.isfile(f):
                os.remove(f)
        got = choose()
        # errors work on each other in a hard-squeezed model, and no part tested alone shows it. So parts whose size was a close call are tested again from
        # inside the plan. That gives one more plan, and again the whole model decides
        if small():
            near, before = os.path.join(sweep, "near.tsv"), W(got["plan"].replace("plan", "types") + ".txt")
            part("near", *given, "--prices", got["prices"], "--lines", before)
            with open(W("logs", "sweep-near.log"), encoding="utf-8") as f:
                say("  " + f.read().strip().split("\n")[-1].removeprefix("part sweep: "))
            if os.path.getsize(near):
                again_from(near, os.path.join(sweep, "near-scores.tsv"), before)
                try:
                    write_plan(got["prices"], W("types-second.txt"), "--from", before, "--named", got["plan"])
                except core.StepFailed as e:   # the first plan is as good as it was
                    warn(f"the second round of tests gave no plan, so the first one stands ({e})")
                else:
                    lines.append(W("types-second.txt"))
                    tables.append(got["prices"])
                    got = choose()
        shutil.copyfile(W(got["plan"].replace("plan", "types") + ".txt"), tf)
        shutil.copyfile(W(got["plan"] + ".json"), W("plan.json"))
        own, seen = part_sweep.apart(part_sweep.read_lines(tf), part_sweep.eye_of(sweep))
        for types, to in ((own, W("types-own.txt")), (seen, W("types-eye.txt"))):
            with open(to, "w", encoding="utf-8") as f:
                f.writelines(f"^{re.escape(n)}$={t.lower()}\n" for n, t in types.items())
        quant("--imatrix", im, "--tensor-type-file", W("types-own.txt"), ref, plan, "Q8_0", log="plan-file")
        if sees:
            quant("--imatrix", eye_im, "--tensor-type-file", W("types-eye.txt"), eye, plan_eye, "Q8_0", log="plan-eye")
        check_file([plan] + [plan_eye] * sees, goal_bytes, W("plan.json"))
        with open(W("logs", "sweep-choose.log"), encoding="utf-8") as f:
            return {"prices": got["prices"], "tables": len(tables), "forecast": re.findall(r"part sweep: (plan-.*)", f.read())}
    chosen = step("plan and write", [goal, sha256(core.script("plain_plan.py"))[:12], sorted((k, pair(f, eyes[k])) for k, f in same.items())], [tf, plan] + [plan_eye] * sees, do_plan)
    say("\n".join("  " + x for x in chosen["forecast"]))
    with open(W("plan.json"), encoding="utf-8") as f:
        p = json.load(f)
    if (p.get("apart") or 0) > APART:
        warn(f"planned from half of the test text, this plan would be {p['apart']:.0%} worse on the other half. The check against the other files, on new text, is what counts")

    # does it win? Asked before the rounding, which is the slow part, against the finished files themselves
    gate = Gate(W("gate"), W("logs"), ll)

    def do_gate():
        # the full model's odds on one text at a time, and for the try-out of the rounding a full-size file and a small one beside them
        disk.clear(work)
        need = disk.odds([cut(n + "-test") for n in kinds], vocab) + os.path.getsize(ref) + os.path.getsize(plan)
        if not disk.takes(work, need):
            raise SystemExit(f"wicktrim: the check of the plan needs {need / 1e9:.0f} GB of free disk, and there is less in {work}. Everything measured so far is kept. "
                             "Make room or take a bigger volume, and run this again: it goes on from here")
        texts = {"seen": {"read": read, **{"sweep-" + n: t["valid"] for n, t in kinds.items()}}, "judge": {n: t["test"] for n, t in kinds.items()}, "words": {n: cut(n + "-test") for n in kinds}}
        if "yours" in parted:
            texts["seen"]["yours"] = W("yours.json")
        sight = {"plan": plan_eye, "full": exact_eye, "rivals": [eyes[k] for k in same], "judge": looks("test"), "seen": [looks("train"), looks("valid")]} if sees else None
        d = gate.plan(ref, im, plan, tf, sweep, chosen["prices"], list(same.values()), texts, reader, exact, sight)
        if d.get("stopped"):
            raise Stopped(reasons(d, against))
        r = {"state": "won", "against": against, "why": [], "round": False, "round_why": ["the plan has no type this rounding works on"]}
        if to_round(part_sweep.read_lines(tf), part_sweep.eye_of(sweep)):
            d = gate.trial(ref, hess)
            r["round"] = not d.get("stopped")
            r["round_why"] = plain(d["stopped"]["why"]) if d.get("stopped") else []
        r["scores"] = {t: gate.scores(t, same) for t in (*texts["judge"], *[EYE] * sees)}   # the last test reads the same words: no file is scored on them twice
        gate.clean()
        return r
    # by content: another maker may put a new file under the same name, at the same size. The last test hangs on this too
    beaten = [sha256(f) for f in (*(a.beat or []), *(a.beat_eye or []))]
    won = step("check that the plan wins", [against, *[os.path.getsize(f) for f in same.values()], beaten], [plan], do_gate)

    def clear():   # the full model's odds, 5 to 10 GB a text. The scores are kept, these are not needed again
        for d in glob.glob(glob.escape(W("kld-")) + "*"):
            shutil.rmtree(d, ignore_errors=True)

    def do_round():
        if not won["round"]:
            return {"used": False, "why": "it was not shown to help on every text (" + "; ".join(won["round_why"]) + ")"}
        own = ["--gate", gate.dir, "--ref", ref, "--file", plan, "--hess", hess, "--out", rounded, "--match", pattern(names) + beside, "--keep", W("rounded-parts"), "--report", W("round.json")]
        if len(mem) > 1:
            core.python("side_by_side.py", ["round", "--cards", str(len(mem)), "--", sys.executable, core.script("iq_round.py"), *own], W("logs", "round.log"), ll.env())
        else:
            core.python("iq_round.py", own, W("logs", "round.log"), ll.env())
        two = {"plan": plan, "rounded": rounded}
        r = {n: measure.kld(ll, exact, cut(n + "-probe"), two, work, pchunks, tctx, "probe-" + n) for n in kinds}
        if sees:
            r[EYE] = measure.look(ll, exact, exact_eye, looks("valid"), {n: (f, plan_eye) for n, f in two.items()}, work, "probe-" + EYE)
        clear()
        return {"used": all(x["rounded"]["kld"] < x["plan"]["kld"] for x in r.values()), "texts": r}
    rnd = step("better rounding", [], [], do_round)
    named = called(stem, tensors(ref), json_of(os.path.join(hf, "config.json")), os.path.getsize(plan), want)
    final = os.path.join(out, named)
    step("finish the file", [rnd["used"]], [final], lambda: shutil.copyfile(rounded if rnd["used"] else plan, final) and None)
    final_eye = os.path.join(out, "mmproj-" + named) if sees else None
    if sees:
        step("finish the picture reader", [], [final_eye], lambda: shutil.copyfile(plan_eye, final_eye) and None)

    # against the others of its size
    files, eyes = {"WickTrim": final, **files}, {"WickTrim": final_eye, **eyes}

    def before(name):
        got = dict((won.get("scores") or {}).get(name) or {})
        plan_row = got.pop("PLAN", None)
        return {**got, **({"WickTrim": plan_row} if plan_row and not rnd["used"] else {})}   # without the rounding, the finished file is the plan

    def test():
        clear()
        r = {**{"test" if n == "wiki" else n: measure.kld(ll, exact, cut(n + "-test"), files, work, tchunks, tctx, "test-" + n, before(n)) for n in kinds}, "yours": None}
        if os.path.isfile(cut("yours-test")):
            r["yours"] = measure.kld(ll, exact, cut("yours-test"), files, work, tchunks, tctx, "yours")
        if sees:
            r[EYE] = measure.look(ll, exact, exact_eye, looks("test"), {k: (f, eyes[k]) for k, f in files.items()}, work, "test-" + EYE, before(EYE))
        r["speed"] = measure.speed(ll, files, work)
        r["sane"] = {k: measure.sane(ll, f, W("logs", "ask-" + k)) for k, f in {"full": frame, **files}.items()}
        clear()
        return r
    res = step("test against the others", [sorted(files)], [], test)
    word, why = measure.verdict(res)
    info = {"model": a.model, "size": want, "beat": ", ".join(beat_name(f, []) for f in a.beat) if a.beat else None, "file": os.path.basename(final), "eye": final_eye and os.path.basename(final_eye), "rival_eyes": bool(a.beat_eye), "bytes": {k: pair(f, eyes[k]) for k, f in files.items()}, "verdict": word, "why": why, "results": res,
            "types": p["types"], "planned": len(p["tensors"]), "count": tested["count"], "perplexity": tested["perplexity"], "warnings": warnings, "forecast": chosen["forecast"], "apart": p.get("apart"), "gate": won, "rounding": rnd, "text": told, "llama_cpp": ll.version(),
            "sha256": sha256(final), "eye_sha256": sha256(final_eye) if sees else None, "seconds": {k: v["seconds"] for k, v in step.done.items()}}
    report.write(out, info)
    say("\n" + report.summary(info))
    say(f"\nThe file and its report are in {out}. The work folder ({W()}) is only needed to run again; delete it to free {folder_bytes(work) / 1e9:.1f} GB.")
    return info


def sweep_progress(log):
    """(tests done, tests to do, minutes left), from the last lines of part_sweep's log. Zeros before the first test"""
    if not os.path.isfile(log):
        return 0, 0, 0
    with open(log, "rb") as f:
        f.seek(max(0, os.path.getsize(log) - 4096))
        m = re.findall(r"part_(?:sweep|read): (\d+)/(\d+) .*about (\d+) min left", f.read().decode("utf-8", "replace"))
    return tuple(map(int, m[-1])) if m else (0, 0, 0)


def hours(minutes):
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


def json_of(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def called(stem, T, config, size, want):
    """the finished file's name: Wicked-[Model]-[weights]-[file size]-[standard type].gguf. A model with experts also says how many of its weights one word uses:
    30B-A3B. What the model's own name already says is not said twice. T: tensors() of the full model"""
    count = {n: math.prod(sh) for n, (_, _, sh) in T.items()}
    short = lambda n: f"{n / 1e9:.2g}B" if n < 9.95e9 else f"{n / 1e9:.0f}B"
    text = config.get("text_config") or config
    first = lambda *keys: next((text[k] for k in keys if isinstance(text.get(k), int) and text[k]), None)
    there, used = first("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"), first("num_experts_per_tok", "moe_top_k", "num_experts_per_token", "moe_k")
    name = stem
    if not re.search(r"(?i)(^|-)\d+(\.\d+)?[bm](-|$)", name):
        name += "-" + short(sum(count.values()))
    if there and used and any("_exps." in n for n in count) and not re.search(r"(?i)(^|-)a\d+(\.\d+)?b(-|$)", name):
        active = sum(c * used / there if "_exps." in n else c for n, c in count.items())
        name = re.sub(r"(?i)((?:^|-)\d+(?:\.\d+)?[bm])(?=-|$)", lambda m: f"{m[1]}-A{short(active)}", name, count=1)
    gb = f"{size / 1e9:.1f}" if size >= 1e9 else f"{size / 1e9:.2f}"
    return f"Wicked-{name}-{gb}GB-{want}.gguf"


def beat_name(path, taken):
    """what the reports call the file to beat"""
    n = os.path.basename(path)[:-5]
    return n if n not in taken and n not in ("WickTrim", "full") else n + " (to beat)"


def to_beat(paths, eyes=None):
    """the size of the files to beat: the smallest one's, and the others must be the same within 1%. eyes: their picture readers, which count too"""
    if eyes and len(eyes) != len(paths):
        raise SystemExit("wicktrim: --beat-eye wants one picture reader (mmproj) for each file to beat, in the same order")
    names = [os.path.basename(p) for p in paths]
    if twice := [n for n in names if names.count(n) > 1]:
        raise SystemExit(f"wicktrim: two files to beat are both named {twice[0]}. Give one of them another name, or only one of them would be tested")
    sizes = [one_to_beat(p) + (one_to_beat(e) if eyes else 0) for p, e in zip(paths, eyes or paths, strict=True)]
    if max(sizes) > 1.01 * min(sizes):
        raise SystemExit(f"wicktrim: the files to beat are not the same size ({min(sizes) / 1e6:.0f} to {max(sizes) / 1e6:.0f} MB). Name files within 1% of each other: a win over another size says nothing")
    return min(sizes)


def one_to_beat(path):
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", path):
        raise SystemExit("wicktrim: --beat needs the file in one piece. Join its parts with llama-gguf-split --merge")
    if not (os.path.isfile(path) and path.lower().endswith(".gguf")):
        raise SystemExit(f"wicktrim: --beat needs a .gguf file, and {path} is not one")
    return os.path.getsize(path)


def not_of(ours, theirs, layer=r"blk\.\d+\."):
    """why a file is not one of this model, or None. ours, theirs: {weight: (type, bytes, shape)}"""
    layers = [n for n, (_, _, sh) in ours.items() if re.match(layer, n) and len(sh) > 1]
    if bad := [n for n in layers if n in theirs and tuple(theirs[n][2]) != tuple(ours[n][2])]:
        return f"{bad[0]} has another shape"
    if lost := [n for n in layers if n not in theirs]:
        return f"it has no {lost[0]}" if len(lost) > len(layers) / 10 else None


def only_of(ours, files, say):
    """the files that are of this model"""
    good = []
    for f in files:
        if why := not_of(ours, tensors(f)):
            say(f"  {f} is left out, it is not a file of this model: {why}")
        else:
            good.append(f)
    return good


def price_table(path):
    """{weight: {type: (bytes, price)}}, without what is kept at full size"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for n, t, b, d in (line.split("\t") for line in f if line.strip()):
            if t not in ("F32", "F16", "BF16"):
                out.setdefault(n, {})[t] = (int(b), float(d))
    return out


def mixed(prices, budget):
    """{name: {weight: type}}: four whole layouts to hold the sum of the parts against. `flat` has every weight at about the same share of its bytes as the
    file asked for, `low` is one clear step harder, and `front` and `back` are `low` in one half of the model and one step up in the other.
    A model with experts gets `start` too, every weight at its biggest type: what flipped expert picks cost before anything is squeezed hard"""
    # only types worth their room: a type that is bigger and worse than another one says nothing about files anyone would make
    prices = {n: {x["type"]: (x["bytes"], x["err"]) for x in clean_ladder([{"type": t, "bytes": b, "err": e} for t, (b, e) in o.items()])} for n, o in prices.items()}
    full = sum(max(o.values())[0] for o in prices.values())
    share = min(budget / full, 1.0)
    at = lambda x: {n: min(o, key=lambda t: abs(o[t][0] / max(o.values())[0] - x)) for n, o in prices.items()}
    flat, low, high = at(share), at(0.7 * share), at(1.4 * share)
    first = part_sweep.front(prices)
    start = {"start": {n: max(o, key=lambda t: o[t][0]) for n, o in prices.items()}} if any("_exps." in n for n in prices) else {}
    return {**start, "flat": flat, "low": low, "front": {n: (low if n in first else high)[n] for n in prices}, "back": {n: (high if n in first else low)[n] for n in prices}}


def dry_size(ll, opts, ref, t, log):
    core.run([ll["llama-quantize"], "--dry-run", *opts, ref, "unused.gguf", t], log, ll.env())
    with open(log, encoding="utf-8", errors="replace") as f:
        m = re.search(r"quant size\s*=\s*([\d.]+) MiB", f.read())
    if not m:
        raise core.StepFailed(f"wicktrim: llama-quantize gave no size for {t} (see {log})")
    return float(m[1]) * 2 ** 20


def pick_stock(size_of, limit):
    """the biggest stock recipe whose file stays under a size"""
    best, sizes = None, {}
    for t in STOCK:
        sizes[t] = size_of(t)
        if sizes[t] <= 0.995 * limit and (best is None or sizes[t] > sizes[best]):   # room for the file's own header
            best = t
    if best is None:
        raise SystemExit(f"wicktrim: the smallest file this model makes is about {min(sizes.values()) / 1e9:.3g} GB")
    return best


def check_file(paths, b, plan):
    """the written file holds what was planned, and is no bigger than the b bytes of the file whose size it was made for. paths: it, and its picture reader if it has one"""
    norm = lambda t: re.sub(r"^(Q\d_K)_[SML]$", r"\1", t.upper())
    with open(plan, encoding="utf-8") as f:
        want = json.load(f)["tensors"]
    got = {n: t for p in paths for n, t in tensors(p).items()}
    bad = [n for n, t in want.items() if n not in got or t not in ("F32", "F16", "BF16") and norm(got[n][0]) != norm(t)]
    if bad:
        raise core.StepFailed(f"wicktrim: llama-quantize wrote {len(bad)} weights at another type than planned, for example {bad[0]}")
    a = sum(map(os.path.getsize, paths))
    if a > b * 1.001 + 65536:
        raise core.StepFailed(f"wicktrim: the file came out at {a} bytes, over the {b} asked for")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def folder_bytes(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs if os.path.isfile(os.path.join(r, f)))
