#!/usr/bin/env python3
"""The fast reader for the tests of single parts. The same tests as part_sweep.cpp, on the same words, in PyTorch.

    part_read.py --model HF_DIR --ref REF.gguf --imatrix IM.gguf --ggml BUILD/bin --arms SWEEP/arms.tsv --out SWEEP/sweep.tsv --words NAME=FILE.words ... [--device cuda]

Squeezing one matrix of layer 20 changes nothing before layer 20. So the full model is read once, what goes into each layer is kept, and a test starts at
the layer it changes: half the work on average, and no test is left out or shortened. The matrix is squeezed by llama.cpp's own library (libggml-base)
with the same importance data, turned back into numbers, and put in the place of the full one.

The arithmetic is 32-bit. In 16 bits, reading adds a KLD of 0.0006 to 0.0009 of its own (Qwen3 0.6B), more than many parts cost at 5 bits and up. A
processor with 16-bit matrix units (AMX) is used all the same, but only on differences: what went into and came out of every matrix of the full model is
kept in 32 bits, and a test multiplies just what is different from it. The rounding is then a small share of the effect, not of the whole.

A graphics card keeps the full model's reading of as many texts as fit. Each matrix is then squeezed once and read on all of them, and the next ones are
squeezed while it reads.

With --plan types.lines the tests are done inside a squeezed model: every matrix has its size in that plan, and an arm is the whole plan with at most one matrix
moved to another size (part_sweep.py near). What is kept of every layer is then the squeezed model's, and the scores are still against the full one.

It reads what it can prove it understands: every row of a GGUF matrix must be found, to the bit, as one row of one of the model's own weights. If some
matrix isn't, or the model has experts (their picks must be held, which part_sweep.cpp does), it says so and ends with exit code 4: use part_sweep.cpp."""

import argparse, ctypes, os, re, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import words  # noqa: E402
from cores import cores, free  # noqa: E402

CANT = 4
ROWS = 256  # guesses in hand at once
FULL = ("F32", "F16", "BF16")


def say(*x):
    print("part_read:", *x, flush=True)


def cant(why):
    say(f"this model needs the other reader: {why}")
    sys.exit(CANT)


# --- squeezing ----------------------------------------------------------------------------------------------------------


class Traits(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("block", ctypes.c_int64), ("inter", ctypes.c_int64), ("size", ctypes.c_size_t), ("quant", ctypes.c_bool), ("back", ctypes.c_void_p), ("ref", ctypes.c_void_p)]


class Ggml:
    """llama.cpp's own squeezing, there and back"""

    def __init__(self, folder, threads):
        names = [n for n in ("libggml-base.so", "libggml-base.dylib", "ggml-base.dll", "libggml-base.dll") if os.path.isfile(os.path.join(folder, n))]
        if not names:
            cant(f"no libggml-base in {folder} (llama.cpp was built without shared libraries)")
        self.g, self.pool, self.k = ctypes.CDLL(os.path.join(folder, names[0])), ThreadPoolExecutor(threads), threads
        self.g.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
        self.g.ggml_get_type_traits.restype, self.g.ggml_get_type_traits.argtypes = ctypes.POINTER(Traits), [ctypes.c_int]
        self.g.ggml_quantize_requires_imatrix.restype = ctypes.c_bool

    def squeezed(self, x, kind, imp):
        """x: rows of 32-bit numbers -> the same after a trip through `kind`"""
        import gguf

        t = int(getattr(gguf.GGMLQuantizationType, kind))
        tr = self.g.ggml_get_type_traits(t)[0]
        if tr.name.decode().upper() != kind:
            sys.exit(f"part_read: this llama.cpp calls type {t} {tr.name.decode()}, not {kind}")
        if imp is None and self.g.ggml_quantize_requires_imatrix(t):
            sys.exit(f"part_read: {kind} needs importance data")
        self.g.ggml_quantize_init(t)
        back = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.back)
        n, w = x.shape
        size = w // tr.block * tr.size
        y, p = np.empty_like(x), imp.ctypes.data if imp is not None else None

        def some(i):
            a, b = n * i // self.k, n * (i + 1) // self.k
            if b > a:
                q = np.empty((b - a) * size, np.uint8)
                self.g.ggml_quantize_chunk(t, x[a:b].ctypes.data, q.ctypes.data, 0, b - a, w, p)
                back(q.ctypes.data, y[a:b].ctypes.data, (b - a) * w)

        list(self.pool.map(some, range(self.k)))
        return y


def importance(path):
    """{tensor: the mean square of what goes into each column}, as llama-quantize takes it"""
    import gguf

    T = {t.name: np.array(t.data, np.float32) for t in gguf.GGUFReader(path).tensors}
    out = {}
    for n, s in T.items():
        if n.endswith(".in_sum2") and (c := T.get(n[:-8] + ".counts")) is not None and c.size == 1:
            out[n[:-8]] = np.ascontiguousarray((s / c.flat[0] if c.flat[0] > 0 else np.ones_like(s)).reshape(-1), np.float32)
    return out


# --- which weight is which ----------------------------------------------------------------------------------------------


def sixteen(x):
    """rows as 16-bit patterns, to be compared to the bit"""
    import torch

    return x.detach().to(torch.bfloat16).contiguous().cpu().view(torch.int16).numpy().view(np.uint16)


def prints(b, key):
    """one number a row"""
    out = np.empty(len(b), np.uint64)
    for i in range(0, len(b), 4096):
        out[i : i + 4096] = (b[i : i + 4096].astype(np.uint64) * key).sum(1, dtype=np.uint64)
    return out


def match(model, ref, names):
    """{GGUF matrix: (its values as a function, the model's own weight, the row there of each of its rows)}. Row orders differ: the converter regroups heads"""
    import gguf, torch
    from gguf.quants import dequantize

    T = {t.name: t for t in gguf.GGUFReader(ref).tensors}
    rng, own, keys = np.random.default_rng(0), {}, {}
    for n, p in model.named_parameters():
        if p.dim() == 2:
            key = keys.setdefault(p.shape[1], rng.integers(1, 2**63, p.shape[1], dtype=np.uint64) | np.uint64(1))
            own[n] = (p, prints(sixteen(p), key))
    out, used = {}, set()
    for n in names:
        w = int(T[n].shape[0])
        values = lambda t=T[n], w=w: np.ascontiguousarray(np.array(dequantize(np.asarray(t.data), t.tensor_type), np.float32).reshape(-1, w))
        x = values()
        if w not in keys:
            cant(f"no weight of the model has rows like {n}")
        mine = prints(sixteen(torch.from_numpy(x)), keys[w])
        blk = re.match(r"blk\.(\d+)\.", n)
        for m, (p, theirs) in own.items():
            at = re.search(r"\.(\d+)\.", m)
            if p.shape != x.shape or m in used or (blk is None) != (at is None) or (blk and int(blk[1]) != int(at[1])):
                continue
            order = np.argsort(theirs, kind="stable")
            put = np.empty(len(mine), np.int64)
            put[np.argsort(mine, kind="stable")] = order
            if np.array_equal(theirs[put], mine):
                out[n] = (values, p, None if np.array_equal(put, np.arange(len(put))) else torch.from_numpy(put))
                used.add(m)
                break
        else:
            cant(f"{n} was not found among the model's own weights")
    return out


# --- reading ------------------------------------------------------------------------------------------------------------


class Matrix:
    """one matrix of the model. Full: W x. Squeezed: put() gives the difference E = W' - W, and the answer is W x + E x.
    With `small` set, W x is put together from what the full model had: y + W (x - x0), the product in 16 bits.
    Inside a plan, `rest` is the difference it has while another matrix is tested, and x0 and y are the squeezed model's"""

    def __init__(self, mod, small):
        import torch

        self.t, self.f, self.w, self.b, self.small, self.e, self.x, self.y = torch, torch.nn.functional.linear, mod.weight.data, mod.bias, small, None, None, None
        self.rest = self.near = None
        if small:
            w = self.w.to(torch.bfloat16)
            if not torch.equal(w.float(), self.w):
                cant("its weights are finer than 16 bits")
            self.w = w
            mod.weight = torch.nn.Parameter(w, requires_grad=False)

    def inside(self, rest):
        self.rest = rest
        self.near = None if rest is None or not self.small else (self.w.float() + rest).to(self.t.bfloat16)

    def now(self):
        """what is added to the full weight: by the test, or else by the plan"""
        return self.rest if self.e is None else self.e

    def full(self, x):
        w = self.w.float()
        self.x, self.y = x, self.f(x, w if self.rest is None else w + self.rest, self.b)
        return self.y

    def __call__(self, x):
        if not self.small:
            w, e = self.w.float(), self.now()   # in 16 bits where the processor reads another text by differences
            return self.f(x, w if e is None else w + e, self.b)
        half = self.t.bfloat16
        y = self.y if x is self.x or self.t.equal(x, self.x) else self.y + self.f((x - self.x).to(half), self.w if self.near is None else self.near)
        return y if self.e is None else y + self.f(x.to(half), (self.e if self.rest is None else self.e - self.rest).to(half))


class Reader:
    def __init__(self, model, small, known):
        """known: the ids of the weights that the GGUF has. A model that can see has the layers of its picture reader too, and those are not in it"""
        import torch

        self.t, self.m = torch, model
        lists = [m for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and n.split(".")[-1] in ("layers", "h", "blocks") and any(id(p) in known for p in m.parameters())]
        if len(lists) != 1:
            cant("its layers were not found")
        self.layers, head, self.words = list(lists[0]), model.get_output_embeddings(), model.get_input_embeddings()
        if type(head) is not torch.nn.Linear:
            cant("its output layer is of another kind")
        self.first = {id(p): i for i, l in enumerate(self.layers) for p in l.parameters()}
        self.write, self.kept, self.start, self.users, self.e = True, {}, 0, {}, None
        self.plan, self.rest = {}, None
        for i, l in enumerate(self.layers):
            l.forward = self.layer(i, l.forward)
        for m in model.modules():
            if type(m) is torch.nn.Linear and (m is head or id(m.weight) in known or id(m.weight) in self.first):
                p, x = id(m.weight), Matrix(m, small)
                self.users[p] = x
                m.forward = self.matrix(x)
                if m is head:
                    self.head, m.forward = x, self.last
        self.tied, embed = id(self.words.weight), self.words.forward

        def look_up(ids):
            e = self.rest if self.e is None else self.e
            return embed(ids) if e is None else embed(ids) + e[ids].to(embed(ids).dtype)

        self.words.forward = look_up

    def room(self, tokens, free):
        """reading by differences keeps what went in and out of every matrix. A text that this doesn't fit for is read in full, in 32 bits, which takes longer"""
        M = [x for x in self.users.values() if x is not self.head]
        need = 4 * tokens * sum(sum(x.w.shape) for x in M) + (2 * sum(x.w.numel() for x in M) if self.plan else 0)   # and the planned weights
        for x in M:
            x.small = need < 0.6 * free
        return M[0].small, need

    def forget(self):
        """let go of what the full model made of the last text, before the next text's takes its place: the two don't fit side by side"""
        self.kept, self.out, self.logits = {}, None, None
        for x in self.users.values():
            x.x = x.y = None

    def inside(self, on):
        """every matrix as planned, or full again"""
        for p, x in self.users.items():
            x.inside(self.plan.get(p) if on else None)
        self.rest = self.plan.get(self.tied) if on else None

    def matrix(self, x):
        return lambda h: x.full(h) if self.write and x.small else x(h)

    def layer(self, i, fn):
        def forward(h, *a, **k):
            if self.write:
                self.kept[i] = h
            elif i < self.start:  # nothing has changed yet: hand on what the full model made
                return (self.kept[i + 1],) if self.tuple else self.kept[i + 1]
            out = fn(h, *a, **k)
            if self.write:
                self.tuple = isinstance(out, tuple)
                self.kept[i + 1] = out[0] if self.tuple else out
            return out

        return forward

    def last(self, h):
        self.out = h
        return self.t.nn.functional.linear(h[:, -1:], self.head.w.float(), self.head.b)

    def put(self, p, e):
        """the matrix whose full weight had the id p is squeezed: e is what that adds to it. None puts back what was there"""
        if p in self.users:
            self.users[p].e = e
        if p == self.tied:
            self.e = e
        self.start = 0 if p == self.tied or e is None else self.first.get(p, len(self.layers))

    def read(self, x):
        """what reaches the output layer at the words that count"""
        self.logits = self.m(input_ids=x.ids, use_cache=False).logits
        return self.out[x.count]


class Text:
    def __init__(self, name, path, device):
        import torch

        self.name = name
        ids, count = words.load(path)
        self.ids, self.count = torch.from_numpy(ids.astype(np.int64)).to(device), torch.from_numpy(count.copy()).to(device)
        self.next, self.piece = torch.roll(self.ids, -1, 1)[self.count], torch.nonzero(self.count)[:, 0]

    def full(self, R):
        """the full model's odds of every word that counts. Inside a plan, the squeezed model then reads the same words, and what it made of them is kept"""
        import torch

        if R.plan:
            R.inside(False)
        R.write, R.start, R.kept = True, 0, {}
        self.h, self.p, self.top, loss = R.read(self), [], [], 0.0
        if not torch.allclose(torch.log_softmax(torch.nn.functional.linear(R.out[-1:, -1], R.head.w.float(), R.head.b), -1), torch.log_softmax(R.logits[-1:, -1].float(), -1), atol=1e-3):
            cant("it changes the odds after its output layer")
        W = R.head.w.float()
        for i in range(0, len(self.h), ROWS):
            l = torch.softmax(torch.nn.functional.linear(self.h[i : i + ROWS], W, R.head.b), -1)
            loss -= float(l.gather(1, self.next[i : i + ROWS, None]).double().log().sum())
            self.p.append(l), self.top.append(l.argmax(-1))
        if R.plan:
            R.kept = {}
            R.inside(True)
            R.read(self)
        R.write, self.kept = False, R.kept
        say(f"the full model's own perplexity on {self.name}: {np.exp(loss / len(self.h)):.1f}")

    def forget(self):
        self.h = self.p = self.top = self.kept = None

    def score(self, R):
        """(KLD of each word, how many keep their likeliest word). With d the change of the log-odds before scaling, KLD = log(sum p exp(d)) - sum p d:
        worked out from the change itself, so small effects are not lost between two large numbers"""
        import torch

        R.kept = self.kept
        h, kl, same, half = R.read(self), [], 0, R.head.w.dtype
        few = 8 if h.device.type == "cpu" else ROWS  # a few words' odds fit in a processor's cache, and every step below goes over them again
        for k, p in enumerate(self.p):
            j = slice(k * ROWS, (k + 1) * ROWS)
            change = torch.nn.functional.linear((h[j] - self.h[j]).to(half), R.head.w)
            if (e := R.head.now()) is not None:
                change = change.float() + torch.nn.functional.linear(h[j].to(half), e.to(half)).float()
            for r in range(0, len(p), few):
                q, d = p[r : r + few], change[r : r + few].float()
                d -= (q * d).sum(-1, keepdim=True)
                d.expm1_().mul_(q)
                kl.append(torch.log1p(d.sum(-1).double()))
                same += int((d.add_(q).argmax(-1) == self.top[k][r : r + few]).sum())
        return torch.cat(kl), same


def groups(T, load, dev, spare=0):
    """the texts in groups whose full readings fit in the card's memory together, in their order. load(text) reads it in full and tries one test on it, spare: bytes
    that a squeezed matrix needs besides. Without a card: one text at a time, main memory is better used for the differences"""
    import torch

    left = deque(T)
    if not dev.startswith("cuda"):
        while left:
            load(left[0])
            yield [left.popleft()]
        return
    empty = lambda: torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    while left:
        now, most = [], 0
        while left:
            torch.cuda.reset_peak_memory_stats(dev)
            try:
                load(left[0])
                most = max(most, torch.cuda.max_memory_allocated(dev) - torch.cuda.memory_allocated(dev))
                full = bool(now) and empty() < 1.3 * most + spare   # there must still be room to read any of them
            except torch.cuda.OutOfMemoryError:
                if not now:
                    raise
                full = True
            if full:
                left[0].forget()
                torch.cuda.empty_cache()
                break
            now.append(left.popleft())
        yield now


def ahead(names, make, room, weigh):
    """(name, make(name)) for every name, in order. With room, the next ones are made in the background while the last one is in use: as many as fit in it
    (weigh(name) is the bytes of one), and never fewer than one"""
    if not room:
        yield from ((n, make(n)) for n in names)
        return
    left, made = deque(names), deque()
    with ThreadPoolExecutor(1) as one:
        try:
            while left or made:
                while left and (not made or sum(weigh(n) for n, _ in made) + weigh(left[0]) <= room):
                    made.append((left[0], one.submit(make, left.popleft())))
                n, f = made.popleft()
                yield n, f.result()
        finally:
            one.shutdown(wait=False, cancel_futures=True)


def give_back():
    """Linux keeps what a program let go of for that same program, and free() then finds too little room to read the next text by differences"""
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError, TypeError):   # not Linux
        pass


def moves(arms, plan):
    """whole plans with at most one matrix moved -> [(arm, matrix, @TYPE)] of just the move, and None for the plan itself"""
    by, many = {}, {n for n, t in plan.items() if t not in FULL}
    for y in arms:
        by.setdefault(y[0], []).append(y)
    out = []
    for name, L in by.items():
        moved = [y for y in L if y[2].lstrip("@") != plan.get(y[1])]
        if len(moved) > 1 or not many <= {n for _, n, _ in L}:
            sys.exit(f"part_read: {name} is not the plan with one matrix moved")
        out.append(moved[0] if moved else (name, None, None))
    return out


def amx():
    try:
        with open("/proc/cpuinfo") as f:
            return "amx_bf16" in f.read(1 << 14)
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("model", "ref", "imatrix", "ggml", "arms", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--words", action="append", required=True, metavar="NAME=FILE")
    ap.add_argument("--threads", type=int, default=cores())
    ap.add_argument("--device", default=None)
    ap.add_argument("--plan", metavar="LINES", help="test inside this plan: every arm is the whole of it, with at most one matrix moved")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(a.arms, encoding="utf-8") as f:
        arms = [l.rstrip("\n").split("\t") for l in f if l.strip()]
    if any("_exps." in n for _, n, _ in arms):
        cant("it has experts, and their picks must be held")
    from part_sweep import mend, read_lines

    plan = {n: t for n, t in read_lines(a.plan).items() if t not in FULL} if a.plan else {}
    if plan:
        arms = moves(arms, plan)
    done = mend(a.out)
    t0 = time.time()
    try:
        try:
            model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
        except (ValueError, KeyError):   # a model that can see. Here it reads words only
            model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32).eval()
    except (ValueError, KeyError, ImportError) as e:
        cant(f"PyTorch doesn't load it ({str(e).splitlines()[0][:200]})")
    W = match(model, a.ref, sorted({n for _, n, _ in arms if n} | set(plan)))
    model.to(dev)
    names = {n: id(p) for n, (_, p, _) in W.items()}
    small = dev == "cpu" and amx()
    R, G, im = Reader(model, small, set(names.values())), Ggml(a.ggml, a.threads), importance(a.imatrix)
    if x := [n for n, p in names.items() if p not in R.users and p != R.tied]:
        cant(f"{x[0]} is not an ordinary matrix")
    T = [Text(*x.split("=", 1), dev) for x in a.words]
    say(f"model loaded in {time.time() - t0:.0f} s, every matrix found in it to the bit, {len(arms)} arms, on {dev}" + (", 16-bit units on differences" if small else ""))
    out, pieces = open(a.out, "a", encoding="utf-8"), open(a.out + ".pieces", "a", encoding="utf-8")

    def write(name, x):
        t = time.time()
        k, same = x.score(R)
        n = len(k)
        if not torch.isfinite(k).all():
            sys.exit(f"part_read: odds that are not numbers in {x.name}")
        each = torch.zeros(len(x.ids), dtype=torch.float64, device=k.device).index_add_(0, x.piece, k).tolist()
        pieces.write(f"{name}\t{x.name}\t{' '.join(f'{v / n:.6g}' for v in each)}\t{float(k.topk(max(1, n // 100)).values.sum() / k.sum()) if k.sum() > 0 else 0:.3f}\n")
        out.write(f"{name}\t{x.name}\t{float(k.mean()):.8g}\t{float(k.std() / n**0.5):.3g}\t{100 * same / n:.2f}\t{n}\t{time.time() - t:.1f}\n")
        out.flush(), pieces.flush()
        return f" {x.name} {float(k.mean()):.6f}"

    todo, t0, read, spent = sum((y[0], t.name) not in done for t in T for y in arms), None, 0, 0.0
    whole = len(arms) * len(T) - todo
    room = min(0.25 * (free() or 0), 6e9) if dev.startswith("cuda") else 0

    def ends(x, first=False):
        now = float(x.score(R)[0].mean())
        if first:
            x.at = now if plan else 0.0
        if (d := abs(now - x.at)) > 1e-6 + 1e-5 * x.at:
            sys.exit(f"part_read: the unchanged model is {d} away from itself: throw this sweep away")

    def load(x):
        if small:
            fits, need = R.room(x.ids.numel(), free() or 0)
            if not fits:
                say(f"{x.name} would need {need / 1e9:.1f} GB to be read by differences: read in full instead")
        x.full(R)
        ends(x, first=True)

    def change(arm):
        """what squeezing adds to the model's own weight"""
        _, n, kind = arm
        if n is None:
            return None
        values, _, rows = W[n]
        w = values()
        e = torch.from_numpy(G.squeezed(w, kind.lstrip("@"), im.get(n)) - w)
        return e if rows is None else torch.empty_like(e).index_copy_(0, rows, e)

    R.plan = {names[n]: change((None, n, t)).to(torch.bfloat16).to(dev) for n, t in plan.items()}
    if plan:
        say(f"{len(plan)} matrices squeezed as planned")
    for now in groups(T, load, dev, 3 * max(4 * p.numel() for _, p, _ in W.values())):   # a text with nothing left to test is read all the same: its own perplexity belongs in this log
        mine = [y for y in arms if any((y[0], x.name) not in done for x in now)]
        if len(T) > 1 and dev != "cpu":
            say(f"on the card together: {', '.join(x.name for x in now)}")
        t0 = t0 or time.time()
        s = time.time()
        for arm, e in ahead(mine, change, room, lambda y: 4 * W[y[1]][1].numel() if y[1] else 0):
            name, n, _ = arm
            R.put(names.get(n), None if e is None else e.to(dev))
            r, line = time.time(), ""
            for x in now:
                if (name, x.name) not in done:
                    line += write(name, x)
                    read += 1
            u = time.time()
            R.put(names.get(n), None)
            say(f"{(whole + read) // len(T)}/{len(arms)} {name}:{line} ({u - s:.1f} s, {u - r:.1f} of them reading text), about {(u - t0) / read * (todo - read) / 60:.0f} min left")
            spent, s = spent + u - r, time.time()
        for x in now:
            if mine:
                ends(x)
            x.forget()
        R.forget()
        give_back()
    say(f"done, {todo} readings in {time.time() - (t0 or time.time()):.0f} s, {spent:.0f} of them reading text")


if __name__ == "__main__":
    main()
