"""wicktrim make: from a Hugging Face model to one plain GGUF and a report. Every step leaves its result in OUT/work, so a
stopped run goes on where it was."""
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

from . import core, measure, report, text
from .gate import ROUNDS, Gate, Stopped, plain, reasons
from .llama import EMBED, HEAD, Llama, STOCK, joining, ladder, parse_size, part_types, pattern, planned, squeezed, tensors


# every step, in order: a window shows them all before the first one starts
STEPS = ("get the model", "convert to GGUF", "8-bit copy", "text to read", "measure what matters", "importance matrix", "check the importance matrix",
         "price every weight at every type", "price the output head and the word embeddings", "check the prices on real layers", "stock file",
         "llama.cpp's own planner at the same size", "plan and write", "check that the plan wins", "better rounding", "finish the file", "test against the others")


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
        self.done[name] = {"key": key, "seconds": round(time.time() - t, 1), "result": r}
        with open(self.path + ".part", "w", encoding="utf-8") as f:
            json.dump(self.done, f, indent=1)
        os.replace(self.path + ".part", self.path)
        self.say(f"{name}: {time.time() - t:.0f} s")
        self.tell(step=name, state="done", seconds=self.done[name]["seconds"])
        return r


def cards():
    """[memory in bytes of each graphics card PyTorch can use]"""
    import torch
    return [torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []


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
    return snapshot_download(model, local_dir=os.path.join(work, "model"),
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "LICENSE*"])


def fits(bytes_, mem, ram=None):
    """does the statistics pass fit? It holds the model in 16 bits and works beside it. No card: 32 bits in main memory"""
    return sum(mem) >= 1.25 * bytes_ if mem else ram is None or ram >= 2.5 * bytes_


def ram():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def make(a, say=print, tell=None):
    out, work = os.path.abspath(a.out), os.path.join(os.path.abspath(a.out), "work")
    os.makedirs(work, exist_ok=True)
    W = lambda *p: os.path.join(work, *p)
    want, limit = parse_size(a.size)
    ll = Llama(a.llama)
    if ll.missing():
        raise SystemExit(f"wicktrim: missing from {ll.root}: {', '.join(ll.missing())}. Run `wicktrim check` for help.")
    prompts = text.read_prompts(a.prompts) if a.prompts else []
    if prompts:
        ll["llama-server"]
    if a.beat and not (os.path.isfile(a.beat) and a.beat.lower().endswith(".gguf")):
        raise SystemExit(f"wicktrim: --beat needs a .gguf file, and {a.beat} is not one")
    q = a.quick
    ctx, chunks, tctx, tchunks, pchunks = (512, 16, 512, 16, 8) if q else (2048, 128, 2048, 32, 16)
    step, jobs = Steps(work, say, tell), os.cpu_count() or 4
    quant = lambda *x, log: core.run([ll["llama-quantize"], *x, jobs], W("logs", log + ".log"), ll.env())

    step.tell(steps=[s for s in STEPS if "planner" not in s or ll.has_planner()])

    # the model
    hf = step("get the model", [a.model], [], lambda: get_model(a.model, work))
    mem, size = cards(), weight_bytes(hf)
    if not size:
        raise SystemExit(f"wicktrim: no .safetensors weights in {hf}")
    if not fits(size, mem, ram()):
        raise SystemExit(f"wicktrim: this model is {size / 1e9:.0f} GB and the statistics need about {size * (1.25 if mem else 2.5) / 1e9:.0f} GB of "
                         f"{'graphics' if mem else 'main'} memory; this computer has {(sum(mem) if mem else ram()) / 1e9:.0f} GB. Use a smaller model or a bigger computer.")
    free = shutil.disk_usage(work).free
    if free < 5 * size and not step.done:
        say(f"warning: a run needs about {5 * size / 1e9:.0f} GB of free disk, and this one has {free / 1e9:.0f} GB")
    stem = re.sub(r"[^\w.-]", "-", os.path.basename(a.model.rstrip("/\\")))
    ref, frame = W("full.gguf"), W("q8.gguf")
    step("convert to GGUF", [], [ref], lambda: core.run([sys.executable, ll.converter, hf, "--outtype", "bf16", "--outfile", ref], W("logs", "convert.log"), ll.env()))
    step("8-bit copy", [], [frame], lambda: quant(ref, frame, "Q8_0", log="q8"))

    # the text
    wiki, code = text.wikitext(a.text or W("text")), text.code(a.text or W("text"))
    read, spans, held = W("read.txt"), W("read.spans.json"), W("held-back.txt")

    def make_text():
        both = []
        for t in (wiki, code):
            with open(t["train"], encoding="utf-8") as f:
                both.append(f.read())
        plain = text.turns(both, 4000, chunks * ctx * 6)
        use, back = text.split_prompts(prompts)
        pairs, kept = [], []
        if prompts:
            with text.Server(ll["llama-server"], frame, W("logs", "server.log"), ll.env("llama-server")) as s:
                pairs, kept = text.answers(s, use, say=say), text.answers(s, back, say=say)
        t, sp = text.blend(pairs, plain, chars=chunks * ctx * 6)
        with open(read, "w", encoding="utf-8", newline="") as f:
            f.write(t)
        with open(spans, "w", encoding="utf-8") as f:
            json.dump({"spans": sp}, f)
        with open(held, "w", encoding="utf-8", newline="") as f:
            f.write("\n\n".join(x for _, x in kept))
        return {"answers": len(pairs), "holdback": len(kept)}

    told = step("text to read", [q, prompts, "with code"], [read, spans, held], make_text)

    # the statistics
    frame_t = tensors(frame)
    every = [n for n, (t, _, sh) in frame_t.items() if t == "Q8_0" and re.match(r"blk\.\d+\..+\.weight$", n)]
    hess, im, seen = W("stats"), W("imatrix.gguf"), W("parts.pt")

    def stats():
        shutil.rmtree(hess, ignore_errors=True)
        core.python("hess_hf.py", ["--model", hf, "--text", read, "--spans", spans, "--out", hess, "--chunks", chunks, "--ctx", ctx, "--devices", max(1, len(mem)),
                                   "--match-gguf", ref, "--only", pattern(every), "--parts", seen], W("logs", "stats.log"), ll.env())
    step("measure what matters", [q, "parts"], [hess, seen], stats)
    step("importance matrix", [q], [im], lambda: core.run([ll["llama-imatrix"], "-m", frame, "-f", read, "-c", ctx, "--chunks", chunks, "--parse-special", "-o", im], W("logs", "imatrix.log"), ll.env("llama-imatrix")))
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
    small = joining(frame_t, names, unseen)   # to be kept at 8 bits where there is room; the ones that have a price are planned where there isn't
    if not names:
        raise SystemExit("wicktrim: this model has no weights left to plan")
    rx, types = pattern(names), ladder(frame_t, names)

    # the price list: each weight at each type
    err = W("prices.tsv")

    def prices():
        os.makedirs(W("types"), exist_ok=True)
        files = []
        for t in types:
            f = W("types", t + ".gguf"); files.append(f)
            if not os.path.isfile(f):
                quant("--imatrix", im, *G, "--tensor-type", f"{rx}={t.lower()}", ref, f + ".part", "Q8_0", log="type-" + t)
                os.replace(f + ".part", f)
        for f in glob.glob(glob.escape(err) + "*"):  # half-written rows of a stopped run would be mixed with the new ones
            os.remove(f)
        core.python("plain_drift.py", ["--ref", ref, "--hess", hess, *[x for f in files for x in ("--type", f)], "--match", rx, "--out", err, "--devices", max(1, len(mem)),
                                       "--workers", len(mem) * 4 if mem else min(4, os.cpu_count() or 1)], W("logs", "prices.log"), ll.env())
        shutil.rmtree(W("types"))
    step("price every weight at every type", [types], [err], prices)

    # the two big parts outside the layers, on the same scale. A model whose parts can't be priced keeps the stock file's types for them
    err2 = W("prices-parts.tsv")

    def part_prices():
        try:
            core.python("parts_drift.py", ["--ref", ref, "--parts", seen, "--quantize", ll["llama-quantize"], "--types", " ".join(part_types(frame_t[EMBED][2][0])),
                                           "--work", W("parts"), "--out", err2], W("logs", "parts.log"), ll.env())
        except core.StepFailed:
            with open(W("logs", "parts.log"), encoding="utf-8", errors="replace") as f:
                why = ([x for x in f.read().split("\n") if x.startswith("parts_drift:")] or ["see logs/parts.log"])[-1].replace("parts_drift: ", "")
            say(f"the output head and the word embeddings were not priced and stay as in the stock file: {why}")
            return {"parts": [], "why": why}
        with open(err2, encoding="utf-8") as f:
            return {"parts": sorted({x.split("\t")[0] for x in f if x.strip()})}
    priced = step("price the output head and the word embeddings", [], [], part_prices)
    parts = priced["parts"]
    if parts and not os.path.isfile(err2):
        raise SystemExit(f"wicktrim: {err2} is gone. Delete the work folder and run again.")

    # check the prices against the real thing, one layer at a time
    layers = sorted({int(n.split(".")[1]) for n in names})
    fixed = W("prices-real", "prices.tsv")

    def probe():
        if len(layers) < 4:
            return {"state": "not checked", "why": "fewer than 4 layers"}
        t, tab = types[0], W("probe.tsv")
        core.python("plain_probe.py", ["--pick", "6", "--err", err], W("logs", "probe-pick.log"))
        with open(W("logs", "probe-pick.log"), encoding="utf-8") as f:
            pick = f.read().strip().split("\n")[-1].split()
        rows = measure.kld(ll, ref, wiki["valid"], {"FRAME": frame}, work, pchunks, tctx, "probe")
        for L in pick:
            f = W(f"probe-{L}.gguf")
            quant("--imatrix", im, *G, "--tensor-type", f"{pattern([n for n in names if n.split('.')[1] == L])}={t.lower()}", ref, f, "Q8_0", log=f"probe-{L}")
            rows.update(measure.kld(ll, ref, wiki["valid"], {f"PROBE-{L}": f}, work, pchunks, tctx, "probe"))
            os.remove(f)
        with open(tab, "w", encoding="utf-8") as f:
            f.writelines(f"{k}\t{v['kld']}\t{v['pm']}\n" for k, v in rows.items())
        rc = core.python("plain_probe.py", ["--err", err, "--kld", tab, "--type", t, "--layers", ",".join(pick), "--out", W("probe.txt")], W("logs", "probe.log"), ok=(0, 2))
        if rc == 0:
            return {"state": "good", "layers": pick}
        core.python("plain_correct.py", ["--err", err, "--kld", tab, "--type", t, "--out", W("prices-real")], W("logs", "correct.log"))
        return {"state": "corrected", "layers": pick}
    probed = step("check the prices on real layers", [q], [], probe)
    use = fixed if probed["state"] == "corrected" else err

    # the stock file of that size
    if limit:
        want = pick_stock(lambda t: dry_size(ll, [*G, "--imatrix", im], ref, t, W("logs", f"size-{t}.log")), limit)
    say(f"size: the bytes of llama.cpp's own {want} file")
    stock = os.path.join(out, f"{stem}-{want}.gguf")
    step("stock file", [want], [stock], lambda: quant("--imatrix", im, *G, ref, stock, want, log="stock"))
    st = tensors(stock)
    files = {f"stock {want}": stock}

    def rival():
        f = W("llamacpp-plan.gguf")
        core.run([ll["llama-quantize"], "--imatrix", im, *G, "--state-file", W("llamacpp.bpw_state"), "--target-size", os.path.getsize(stock), ref, f, jobs], W("logs", "llamacpp-plan.log"), ll.env())
        return True
    if ll.has_planner():
        step("llama.cpp's own planner at the same size", [], [W("llamacpp-plan.gguf")], rival)
        files["llama.cpp planner"] = W("llamacpp-plan.gguf")
    if a.beat:
        files[beat_name(a.beat, files)] = os.path.abspath(a.beat)
    to_beat = list(files)[-1]   # the file somebody named, else llama.cpp's own plan, else the stock file
    got = settle(small, frame_t, st, names, [err])
    if parts:   # they join only if there is room for them without giving up a small matrix
        more = settle(small, frame_t, st, [*names, *parts], [err, err2])
        if more and (not got or len(more[0]) >= len(got[0])):
            got = more
        else:
            parts, priced = [], {"parts": [], "why": "there is no room for them in a file this small"}
    if not got:
        raise SystemExit(f"wicktrim: even at their smallest types these weights are bigger than llama.cpp's {want} file. Ask for a bigger size.")
    small, chosen, budget = got
    kept = {n: frame_t[n][0] for k in small for n in k}
    if kept:
        say(f"kept at 8 bits: {len(kept)} small matrices, {sum(frame_t[n][1] for n in kept) / 1e6:.1f} MB, taken from the plan's bytes")

    # the plan, and the file
    tf, plan, rounded = W("types.txt"), W("plan.gguf"), W("rounded.gguf")

    def do_plan():
        with open(W("prices-plan.tsv"), "w", encoding="utf-8") as f:
            for p in [use, *([err2] if parts else [])]:
                with open(p, encoding="utf-8") as g:
                    f.writelines(x for x in g if x.split("\t")[0] in chosen)
        core.python("plain_plan.py", ["--err", W("prices-plan.tsv"), "--budget-bytes", budget, "--out", tf, "--report", W("plan.json")], W("logs", "plan.log"))
        with open(tf, "a", encoding="utf-8") as f:   # everything the planner leaves alone is as in the stock file
            f.writelines(f"^{re.escape(n)}$={kept.get(n, t).lower()}\n" for n, (t, _, _) in st.items() if n not in chosen and t not in ("F32", "F64"))
        write_plan(tf)

    def write_plan(lines, plan=plan, report=W("plan.json")):
        keep = [x for o, n in (("--token-embedding-type", EMBED), ("--output-tensor-type", HEAD)) if n in st and n not in chosen and st[n][0] not in ("F32", "F64") for x in (o, st[n][0].lower())]
        quant("--imatrix", im, "--tensor-type-file", lines, *keep, ref, plan, want, log="plan-file")
        check_file(plan, stock, st, chosen, report, kept)
    step("plan and write", [want, len(names), parts, *([sorted(kept)] if kept else [])], [tf, plan], do_plan)

    # would it win? Asked before the rounding, which is the slow part
    gate = Gate(W("gate"), W("logs"), ll)

    def can_round(report=W("plan.json")):
        with open(report, encoding="utf-8") as f:
            return bool(set(json.load(f)["types"]) & ROUNDS)

    def do_gate():
        if len(layers) < 4:
            return {"state": "not checked", "why": "fewer than 4 layers", "round": True}
        texts = {"plan": {"wiki": wiki["valid"], "code": code["valid"]}, "seen": {"read": read}, "judge": {"wiki": wiki["test"], "code": code["test"]}}
        d = gate.plan(ref, im, plan, tf, W("prices-plan.tsv"), files[to_beat], texts, tchunks, tctx)
        lost = d.get("stopped")
        if lost and not a.anyway:
            raise Stopped(reasons(d, to_beat))
        lines, new = d.get("plan", {}).get("file", tf), d.get("plan", {}).get("remade", False)
        if new:   # planned again from corrected prices, and measured closer
            say("the plan was made again from corrected prices")
            use_types(W("plan.json"), gate.read_types(lines), W("plan-2.json"))
            write_plan(lines, W("plan-2.gguf"), W("plan-2.json"))
        r = {"state": "lost" if lost else "won", "against": to_beat, "why": plain((lost or d["judge"])["why"]), "remade": new, "lines": lines, "round": True}
        if not lost and can_round(W("plan-2.json") if new else W("plan.json")):
            d = gate.trial(ref, hess)
            lost = d.get("stopped")
            if lost and lost["check"] == "rounding" and not a.anyway:   # the plan is good without it
                r.update(round=False, round_why=plain(lost["why"]))
            elif lost and not a.anyway:
                raise Stopped(reasons(d, to_beat))
            elif lost:
                r.update(state="lost", why=plain(lost["why"]))
        gate.clean()
        return r
    won = step("check that the plan wins", [to_beat, os.path.getsize(files[to_beat]), a.anyway], [plan], do_gate)
    planned_as = W("plan.json")
    if won.get("remade"):
        plan, planned_as = W("plan-2.gguf"), W("plan-2.json")

    def do_round():
        if not can_round(planned_as):
            return {"used": False, "why": "the plan has no type this rounding works on"}
        if not won["round"]:
            return {"used": False, "why": "tried on three layers, it did not help on every text (" + "; ".join(won["round_why"]) + ")"}
        if won["state"] != "not checked":
            gate.require(won["lines"], a.anyway)
        core.python("iq_round.py", ["--ref", ref, "--file", plan, "--hess", hess, "--out", rounded, "--match", pattern([n for n in names if n in chosen]), "--report", W("round.json")], W("logs", "round.log"), ll.env())
        two = {"plan": plan, "rounded": rounded}
        r, c = measure.kld(ll, ref, wiki["valid"], two, work, pchunks, tctx, "probe"), measure.kld(ll, ref, code["valid"], two, work, pchunks, tctx, "probe-code")
        return {"used": all(x["rounded"]["kld"] < x["plan"]["kld"] for x in (r, c)), **r, "code": c}
    rnd = step("better rounding", [], [], do_round)
    final = os.path.join(out, f"{stem}-WickTrim-{want}.gguf")
    step("finish the file", [rnd["used"]], [final], lambda: shutil.copyfile(rounded if rnd["used"] else plan, final) and None)

    # against the others of its size
    files = {"WickTrim": final, **files}

    def test():
        for d in glob.glob(glob.escape(W("kld-test")) + "*") + glob.glob(glob.escape(W("kld-yours")) + "*"):
            shutil.rmtree(d, ignore_errors=True)
        r = {"test": measure.kld(ll, ref, wiki["test"], files, work, tchunks, tctx, "test"),
             "code": measure.kld(ll, ref, code["test"], files, work, tchunks, tctx, "test-code"), "yours": None}
        n = os.path.getsize(held) // (4 * tctx)   # about 4 letters a word piece
        if n >= 4:
            r["yours"] = measure.kld(ll, ref, held, files, work, min(n, tchunks), tctx, "yours")
        r["speed"] = measure.speed(ll, files, work)
        r["sane"] = {k: measure.sane(ll, f, W("logs", "ask-" + k)) for k, f in {"full": frame, **files}.items()}
        return r
    res = step("test against the others", [q, sorted(files)], [], test)
    word, why = measure.verdict(res)
    with open(planned_as, encoding="utf-8") as f:
        p = json.load(f)
    info = {"model": a.model, "size": want, "file": os.path.basename(final), "bytes": {k: os.path.getsize(f) for k, f in files.items()}, "verdict": word, "why": why, "results": res,
            "types": p["types"], "planned": len(chosen), "kept": len(kept), "parts": {n: p["tensors"][n] for n in parts}, "parts_why": priced.get("why"),
            "unplanned": squeezed(st, chosen | set(kept)), "prices": probed, "gate": won, "rounding": rnd, "text": told, "quick": q, "llama_cpp": ll.version(),
            "sha256": sha256(final), "seconds": {k: v["seconds"] for k, v in step.done.items()}}
    report.write(out, info)
    say("\n" + report.summary(info))
    say(f"\nThe file and its report are in {out}. The work folder ({W()}) is only needed to run again; delete it to free {folder_bytes(work) / 1e9:.1f} GB.")
    return info


def beat_name(path, taken):
    """what the reports call the file to beat"""
    n = os.path.basename(path)[:-5]
    return n if n not in taken and n not in ("WickTrim", "full") else n + " (to beat)"


def use_types(report, types, to):
    """plan.json for another plan's types: the same weights in the same bytes. Its summed price was for the first plan, so that goes"""
    with open(report, encoding="utf-8") as f:
        p = json.load(f)
    p["tensors"] = {n: types[n] for n in p["tensors"]}
    p["types"] = {t: sum(x == t for x in p["tensors"].values()) for t in sorted(set(p["tensors"].values()))}
    p.pop("drift", None)
    with open(to, "w", encoding="utf-8") as f:
        json.dump(p, f, indent=1)


def settle(small, q8, stock, names, prices):
    """(the kinds of small matrices kept at 8 bits, the weights left to plan, the bytes for them), or None if nothing fits. The file keeps the stock file's
    size, so the small ones' extra bytes come out of the plan's, which must still hold every planned weight at its smallest type. The last kinds go
    first, and those with a price go back into the plan"""
    least = {}
    for p in prices:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    n, _, b = line.split("\t")[:3]
                    least[n] = min(int(b), least.get(n, int(b)))
    for k in range(len(small), -1, -1):
        kept = {n for ns in small[:k] for n in ns}
        plan = {n for n in names if n not in kept}
        budget = sum(stock[n][1] for n in plan) - sum(q8[n][1] - stock[n][1] for n in kept)
        if plan and budget >= sum(least[n] for n in plan):
            return list(small[:k]), plan, budget
    return None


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
        raise SystemExit(f"wicktrim: the smallest file this model makes is about {min(sizes.values()) / 1e9:.1f} GB")
    return best


def check_file(path, stock, st, names, plan, kept=None):
    """the written file holds what was planned, and is no bigger than the stock file"""
    norm = lambda t: re.sub(r"^(Q\d_K)_[SML]$", r"\1", t.upper())
    with open(plan, encoding="utf-8") as f:
        want = json.load(f)["tensors"]
    got = tensors(path)
    bad = [n for n, (t, _, _) in st.items() if n not in got or norm(got[n][0]) != norm(want[n] if n in names else (kept or {}).get(n, t))]
    if bad:
        raise core.StepFailed(f"wicktrim: llama-quantize wrote {len(bad)} weights at another type than planned, for example {bad[0]}")
    a, b = os.path.getsize(path), os.path.getsize(stock)
    if a > b * 1.001 + 65536:
        raise core.StepFailed(f"wicktrim: the file came out at {a} bytes, over the stock file's {b}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def folder_bytes(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs if os.path.isfile(os.path.join(r, f)))
