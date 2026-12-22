"""How far a squeezed file's next-word odds are from the full model's, how fast it writes, and what that adds up to."""
import csv

import os
import re
import subprocess

from . import core

PROMPTS = (("The capital of France is", r"\bParis\b"), ("Two plus two equals", r"\b(4|four)\b"))


def parse_kld(log):
    """llama-perplexity's closing lines -> {kld, pm, same_top}, or None"""
    k = re.search(r"Mean\s+KLD:\s+(-?[\d.]+)\s+±\s+([\d.]+)", log)
    s = re.search(r"Same top p:\s+([\d.]+)", log)
    return {"kld": float(k[1]), "pm": float(k[2]), "same_top": float(s[1]) if s else None} if k else None


def kld(ll, ref, text, files, work, chunks, ctx, name):
    """{file label: {kld, pm, same_top}} against the full model on one text. The full model's odds are saved once"""
    d = os.path.join(work, "kld-" + name)
    os.makedirs(d, exist_ok=True)
    base, exe, env, out = os.path.join(d, "base.kld"), ll["llama-perplexity"], ll.env("llama-perplexity"), {}
    if not os.path.isfile(base):
        core.run([exe, "-m", ref, "-f", text, "-c", ctx, "--chunks", chunks, "--kl-divergence-base", base + ".part"], os.path.join(d, "base.log"), env)
        os.replace(base + ".part", base)
    for label, f in files.items():
        log = os.path.join(d, label + ".log")
        for _ in range(2):   # a run can end before llama.cpp's log thread writes the closing lines: read it once more
            r = None
            if os.path.isfile(log):
                with open(log, encoding="utf-8", errors="replace") as h:
                    r = parse_kld(h.read())
            if r is None:
                core.run([exe, "-m", f, "-c", ctx, "--chunks", chunks, "--kl-divergence-base", base, "--kl-divergence"], log, env)
        with open(log, encoding="utf-8", errors="replace") as h:
            out[label] = parse_kld(h.read())
        if out[label] is None:
            raise core.StepFailed(f"wicktrim: no result for {label} in {log}")
    return out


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


def sane(ll, f, log):
    """how many of the two one-line questions a file gets right"""
    ok = 0
    for i, (q, want) in enumerate(PROMPTS):
        p = f"{log}-{i}.txt"
        core.run([ll["llama-completion"], "-m", f, "-c", "512", "-p", q, "-n", "16", "--temp", "0", "-no-cnv", "--no-display-prompt"], p, ll.env("llama-completion"))
        with open(p, encoding="utf-8", errors="replace") as h:
            ok += bool(re.search(want, h.read().split("\n", 1)[1].replace(q, ""), re.I))
    return ok


def compare(a, b):
    """'closer', 'further' or 'tie': a against b, by more than both error margins together"""
    gap = b["kld"] - a["kld"]
    m = a["pm"] + b["pm"]
    return "closer" if gap > m else "further" if -gap > m else "tie"


def verdict(res, ours="WickTrim", floor=0.97):
    """what a run may claim. res: {"test": {label: kld row}, "yours": the same or None, "speed": {label: t/s}, "sane":
    {label: right answers, "full": the full model's}}. Returns (word, reasons)

    better: closer to the full model than every other file of its size, on the test text, and not further on your own text,
    and not slower than 97% of the stock file. broken: it fails a question the full model answers"""
    t, why = res["test"], []
    rivals = [k for k in t if k != ours]
    c = {k: compare(t[ours], t[k]) for k in rivals}
    for k in rivals:
        why.append(f"{'closer to the full model than' if c[k] == 'closer' else 'further from the full model than' if c[k] == 'further' else 'level with'} {k} (KLD {t[ours]['kld']:.4f} against {t[k]['kld']:.4f})")
    worse = [k for k in rivals if res.get("yours") and k in res["yours"] and compare(res["yours"][ours], res["yours"][k]) == "further"]
    why += [f"further from the full model than {k} on your own text" for k in worse]
    s = res.get("speed") or {}
    slow = [k for k in rivals if s.get(ours) and s.get(k) and s[ours] < floor * s[k]]
    why += [f"writes at {s[ours] / s[k]:.0%} of {k}'s speed" for k in slow]
    q = res.get("sane") or {}
    if q and q.get(ours, 0) < q.get("full", 0):
        return "broken", [f"it answers {q[ours]} of the {len(PROMPTS)} one-line questions, the full model {q['full']}"] + why
    if any(v == "further" for v in c.values()) or worse:
        return "worse", why
    if all(v == "closer" for v in c.values()):
        return ("slower" if slow else "better"), why
    return "tie", why


