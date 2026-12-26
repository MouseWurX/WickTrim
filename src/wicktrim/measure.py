"""How far a squeezed file's next-word odds are from the full model's, how fast it writes, and what that adds up to."""
import csv
import math
import os
import re
import shutil
import subprocess

from . import core
from .scripts import keep_rule, words
from .scripts.cores import cores
from .pictures import ALL_KINDS

PROMPTS = (("The capital of France is", r"\bParis\b"), ("Two plus two equals", r"\b(4|four)\b"))


def parse_kld(log):
    """llama-perplexity's closing lines -> {kld, pm, same_top}, or None"""
    k = re.search(r"Mean\s+KLD:\s+(-?[\d.]+)\s+±\s+([\d.]+)", log)
    s = re.search(r"Same top p:\s+([\d.]+)", log)
    return {"kld": float(k[1]), "pm": float(k[2]), "same_top": float(s[1]) if s else None} if k else None


def kld(ll, ref, text, files, work, chunks, ctx, name, known=None):
    """{file label: {kld, pm, same_top}} against the full model on one text. The full model's odds are saved once, and a
    score is used again only while it is newer than the file it is about. text: a text file, or .words that are cut already: ll.reader (part_sweep) then
    saves the odds, and llama-perplexity reads the words from there. known: rows made before on these same words, by file label"""
    if known:
        left = {k: f for k, f in files.items() if k not in known}
        new = kld(ll, ref, text, left, work, chunks, ctx, name) if left else {}
        return {k: known[k] if k in known else new[k] for k in files}
    if str(text).endswith(".words"):   # long chats are cut into fewer and longer pieces
        chunks, ctx = words.load(text)[0].shape
    d = os.path.join(work, f"kld-{name}-{ctx}x{chunks}")
    os.makedirs(d, exist_ok=True)
    base, exe, env, out = os.path.join(d, "base.kld"), ll["llama-perplexity"], ll.env("llama-perplexity"), {}

    def odds():
        if not os.path.isfile(base):
            if str(text).endswith(".words"):
                core.run([ll.reader, "--ref", ref, "--words", f"text={text}", "--base", base + ".part", "--threads", cores()], os.path.join(d, "base.log"), env)
            else:
                core.run([exe, "-m", ref, "-f", text, "-c", ctx, "--chunks", chunks, "--kl-divergence-base", base + ".part"], os.path.join(d, "base.log"), env)
            os.replace(base + ".part", base)
    for label, f in files.items():
        log = os.path.join(d, label + ".log")
        for again in (False, True):   # a run can end before llama.cpp's log thread writes the closing lines: read it once more
            r = None
            if os.path.isfile(log) and (again or os.path.getmtime(log) >= os.path.getmtime(f)):
                with open(log, encoding="utf-8", errors="replace") as h:
                    r = parse_kld(h.read())
            if r is None:
                odds()
                core.run([exe, "-m", f, "-c", ctx, "--chunks", chunks, "--kl-divergence-base", base, "--kl-divergence"], log, env)
        with open(log, encoding="utf-8", errors="replace") as h:
            out[label] = parse_kld(h.read())
        if out[label] is None:
            if os.path.isfile(base):
                os.remove(base)   # a full disk leaves it cut short, and llama.cpp doesn't call that an error
            raise core.StepFailed(f"wicktrim: no result for {label} in {log}. {shutil.disk_usage(d).free / 1e9:.0f} GB of disk is free, and the full model's odds take 5 to 10 GB a text. Make room if it is less, then run this again")
        if str(text).endswith(".words"):
            x = words.scored(text)
            out[label].update(kld=out[label]["kld"] * x, pm=out[label]["pm"] * x, same_top=min(100, out[label]["same_top"] * x) if out[label]["same_top"] is not None else None)
    if os.path.isfile(base):   # 5 to 20 GB, and the next text needs the room
        os.remove(base)
    return out


def look(ll, ref, eye, looks, pairs, work, name, known=None):
    """kld() on questions about pictures. pairs: {label: (file, its picture reader)}. ref, eye: the full ones"""
    d, out = os.path.join(work, f"kld-{name}"), dict(known or {})
    os.makedirs(d, exist_ok=True)
    odds, go, env = os.path.join(d, "base.kld"), [ll.reader, "--pictures", f"pictures={looks}", "--threads", cores()], ll.env("llama-perplexity")
    for i, (label, (f, e)) in enumerate(pairs.items()):
        if label in out:
            continue
        if not os.path.isfile(odds):
            core.run([*go, "--ref", ref, "--mmproj", eye, "--keep-odds", odds + ".part"], os.path.join(d, "base.log"), env)
            os.replace(odds + ".part", odds)
        one = os.path.join(d, f"{i}.tsv")
        if os.path.exists(one):
            os.remove(one)
        core.run([*go, "--ref", f, "--mmproj", e, "--against", odds, "--as", "file", "--out", one], os.path.join(d, f"{i}.log"), env)
        with open(one, encoding="utf-8") as h:
            k, pm, top = map(float, h.read().split("\t")[2:5])
        out[label] = {"kld": k, "pm": pm, "same_top": top}
    if os.path.isfile(odds):
        os.remove(odds)
    return {k: out[k] for k in pairs}


def write_speed(path):
    """tokens a second written, from llama-bench's csv"""
    with open(path, encoding="utf-8") as f:
        v = [float(r["avg_ts"]) for r in csv.DictReader(l for l in f if l.startswith('"') or l.startswith("build_commit")) if int(r["n_gen"]) > 0]
    return sum(v) / len(v) if v else None


def speed(ll, files, work, rounds=3):
    """{label: tokens a second}: the files take turns, so a computer that warms up is fair to all of them"""
    got = {k: [] for k in files}
    for r in range(rounds):
        for k, f in files.items():
            p = os.path.join(work, f"bench-{k}-{r}.csv")
            with open(p, "w", encoding="utf-8") as h:
                rc = core.wait(core.start([ll["llama-bench"], "-m", f, "-p", "0", "-n", "64", "-r", "1", "-o", "csv"], stdin=subprocess.DEVNULL, stdout=h, stderr=subprocess.DEVNULL, env={**os.environ, **ll.env("llama-bench")}))
            v = write_speed(p) if rc == 0 else None
            if v:
                got[k].append(v)
    return {k: sum(v) / len(v) if v else None for k, v in got.items()}


def right(q, want, said):
    return bool(re.search(want, said.replace(q, ""), re.I))


def sane(ll, f, log):
    """which of the two one-line questions a file gets right: [bool, bool]. Only what the model wrote is read: llama.cpp's
    own log lines beside it are full of numbers"""
    ok = []
    for i, (q, want) in enumerate(PROMPTS):
        cmd = [ll["llama-completion"], "-m", f, "-c", "512", "-p", q, "-n", "16", "--temp", "0", "-no-cnv", "--no-display-prompt"]
        with open(f"{log}-{i}.txt", "w+", encoding="utf-8", errors="replace") as h, open(f"{log}-{i}.log", "w", encoding="utf-8") as e:
            if core.wait(core.start(cmd, stdin=subprocess.DEVNULL, stdout=h, stderr=e, env={**os.environ, **ll.env("llama-completion")})):
                raise core.StepFailed(f"wicktrim: llama-completion stopped. Full log: {log}-{i}.log")
            h.seek(0)
            ok.append(right(q, want, h.read()))
    return ok


def compare(a, b):
    """'closer', 'further' or 'tie' on one text: a against b, beyond twice the noise"""
    state = keep_rule.judged({"t": (a["kld"], a["pm"])}, {"t": (b["kld"], b["pm"])})["texts"]["t"]["state"]
    return {"ahead": "closer", "lost": "further"}.get(state, "tie")


SAID = {"closer": "closer to the full model than", "further": "further from the full model than", "tie": "level with"}


def verdict(res, ours="WickTrim", floor=0.90):
    """what a run may claim. res: {"test": {label: kld row} on Wikipedia, "code", "medicine" and so on (text.KINDS): the same, "yours": the same or None, "speed": {label: t/s}, "sane":
    {label: which questions it gets right, "full": the full model's}}. Returns (word, reasons)

    better: against every other file it was tested against, it wins clearly overall and is not worse on any text (scripts/keep_rule.py), nor on your own text,
    and writes at no less than 90% of any of those files' speed. broken: it fails a question the full model answers"""
    t, why = res["test"], []
    rivals = [k for k in t if k != ours]
    texts = {"Wikipedia": t, **{said: res[n] for n, said in ALL_KINDS.items() if res.get(n)}}
    c = {}
    for k in rivals:
        by = {n: compare(x[ours], x[k]) for n, x in texts.items()}
        j = keep_rule.judged(*({n: (x[f]["kld"], x[f]["pm"]) for n, x in texts.items()} for f in (ours, k)))
        c[k] = "further" if "further" in by.values() or math.log(j["overall"]) > keep_rule.TIMES * j["noise"] else "closer" if j["keep"] else "tie"
        for n, x in texts.items():
            why.append(f"{SAID[by[n]]} {k}" + (f" on {n}" if len(texts) > 1 else "") + f" (KLD {x[ours]['kld']:.4f} against {x[k]['kld']:.4f})")
        if len(texts) > 1:
            why.append(f"against {k}, {keep_rule.said(j).replace('MORE', 'more')}")
    worse = [k for k in rivals if res.get("yours") and k in res["yours"] and compare(res["yours"][ours], res["yours"][k]) == "further"]
    why += [f"further from the full model than {k} on your own text" for k in worse]
    s = res.get("speed") or {}
    slow = [k for k in rivals if s.get(ours) and s.get(k) and s[ours] < floor * s[k]]
    why += [f"writes at {int(100 * s[ours] / s[k])}% of {k}'s speed" for k in slow]
    q = res.get("sane") or {}
    lost = [i for i, (a, b) in enumerate(zip(q.get("full", []), q.get(ours, []))) if a and not b]
    if lost:
        for i in lost:
            also = [k for k in rivals if k in q and not q[k][i]]
            why.insert(0, f"it can't finish \"{PROMPTS[i][0]}\", the full model can" + (f" ({' and '.join(also)} can't either)" if also else ""))
        return "broken", why
    if any(v == "further" for v in c.values()) or worse:
        return "worse", why
    if all(v == "closer" for v in c.values()):
        return ("slower" if slow else "better"), why
    return "tie", why


