"""The check before the slow part: is this plan worth rounding? scripts/plan_gate.py does the measuring; this runs it and reads its answer."""
import hashlib
import json
import os
import re
import shutil

from . import core
from .pictures import ALL_KINDS as KINDS

# the types iq_round.py works on
ROUNDS = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q2_0", "IQ4_NL", "MXFP4", "Q5_0", "Q4_K", "Q5_K", "Q6_K"}


class Stopped(SystemExit):
    """the plan would not win: not a fault, so it is told apart from one"""


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        one = hashlib.sha256()
        with open(p, "rb") as f:   # model files: a piece at a time
            for b in iter(lambda: f.read(1 << 24), b""):
                one.update(b)
        h.update(one.digest())
    return h.hexdigest()


def same_file(a, b):
    """b is a, without a second copy on the disk where the disk can do that"""
    if not os.path.exists(b):
        os.makedirs(os.path.dirname(b), exist_ok=True)
        try:
            os.link(a, b)
        except OSError:
            shutil.copyfile(a, b)


class Gate:
    def __init__(self, folder, logs, ll):
        self.dir, self.logs, self.bin, self.env = folder, logs, os.path.dirname(ll["llama-perplexity"]), ll.env()

    def p(self, *x):
        return os.path.join(self.dir, *x)

    def read(self):
        if not os.path.isfile(self.p("gate.json")):
            return {}
        with open(self.p("gate.json"), encoding="utf-8") as f:
            return json.load(f)

    def call(self, what, *args):
        return core.python("plan_gate.py", [what, "--out", self.dir, *args], os.path.join(self.logs, f"gate-{what}.log"), self.env, ok=(0, 3))

    def plan(self, ref, im, plan, lines, sweep, prices, rivals, texts, reader, exact=None, sight=None):
        """every part tested, and the plan ahead of the rivals' finished files. texts: {"seen" | "judge" | "words": {name: file}}, where words are the judge texts
        as they are read (words.py). exact: the full model in 32 bits, to read its odds from. -> gate.json, where "stopped" is set
        for a plan that would not win. sight, for a model that can see: {"plan": the plan's picture reader, "full": the full one, "rivals": [each rival's],
        "judge": questions about pictures, "seen": [those that were planned on]}"""
        eyes = [*sight["rivals"], sight["plan"], sight["judge"], *sight["seen"]] if sight else []
        now, old = digest([core.script("plan_gate.py"), lines, prices, *rivals, *texts["seen"].values(), *texts["judge"].values(), *texts["words"].values(), *eyes]), self.p("inputs.txt")
        before = None
        if os.path.isfile(old):
            with open(old, encoding="utf-8") as f:
                before = f.read()
        if before != now:   # another plan's answers, or an older script's, say nothing about this one
            shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir, exist_ok=True)
        with open(old, "w", encoding="utf-8") as f:
            f.write(now)
        same_file(plan, self.p("files", "PLAN.gguf"))
        if sight:
            same_file(sight["plan"], self.p("files", "PLAN-eye.gguf"))
        more = ["--rival-eye", *sight["rivals"], "--read-eye", sight["full"], "--judge-pictures", sight["judge"], "--seen-pictures", *sight["seen"]] if sight else []
        named = lambda k: [f"{n}={f}" for n, f in texts[k].items()]
        self.call("run", "--ref", ref, "--imatrix", im, "--llama", self.bin, "--offload", "", "--sweep", sweep, "--prices", prices, "--types", lines, "--rival-file", *rivals,
                  "--seen-text", *named("seen"), "--judge-text", *named("judge"), "--judge-words", *named("words"), "--reader", reader, "--read-ref", exact or ref, *more)
        return self.read()

    def trial(self, ref, hess):
        """check 3: the rounding, on three layers"""
        self.call("trial", "--ref", ref, "--llama", self.bin, "--offload", "", "--hess", hess)
        return self.read()

    def scores(self, text, files):
        """{label: {kld, pm, same_top}} for the plan and the finished files it was held against, on one judge text. files: {label: path}"""
        path, rows = self.p("scores", f"judge-{text}", "kld.tsv"), {}
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                for x in f:
                    n, k, m, top = x.rstrip("\n").split("\t")
                    rows[n] = {"kld": float(k), "pm": float(m), "same_top": float(top) if top else None}
        named = {"PLAN": "PLAN", **{k: os.path.basename(f)[: -len(".gguf")] for k, f in files.items()}}
        return {k: rows[n] for k, n in named.items() if n in rows}

    def clean(self):
        shutil.rmtree(self.p("files"), ignore_errors=True)
        shutil.rmtree(self.p("scores"), ignore_errors=True)


FIX = {"parts": "run it again: the tests that are there are kept, and only the missing ones run", "plan": "ask for another size",
       "size": "ask for the size of the file you want to beat", "rounding": "keep the ordinary rounding",
       "text": "the test text shares passages with the text the plan read: use other files in the --text folder"}


def plain(why):
    """plan_gate's lines in the words of the report"""
    return [re.sub(r"\b(" + "|".join(KINDS) + "):", lambda m: KINDS[m[1]] + ":", w).replace(" MORE ", " more ") for w in why]


def reasons(d, rival):
    """what a person reads when the run stops"""
    s = d["stopped"]
    head = {"plan": f"Stopped before the slow part: this plan would not beat {rival}.", "parts": "Stopped: not every part of the model was tested at every size."}.get(s["check"], "Stopped before the slow part.")
    return "\n".join([head, *(f"  - {w}" for w in plain(s["why"])), f"What you can do: use {rival}, or {FIX[s['check']]}." if s["check"] == "plan" else f"What you can do: {FIX[s['check']]}.",
                      "Everything measured so far is kept."])
