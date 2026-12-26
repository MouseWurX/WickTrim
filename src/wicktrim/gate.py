"""The check before the slow part: is this plan worth rounding? scripts/plan_gate.py does the measuring; this runs it and reads its answer."""
import hashlib
import json
import os
import shutil

from . import core

# the types iq_round.py works on
ROUNDS = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q2_0", "IQ4_NL", "MXFP4", "Q5_0", "Q4_K", "Q5_K", "Q6_K"}
ANYWAY = "the user chose to go on with --anyway"


class Stopped(SystemExit):
    """the plan would not win: not a fault, so it is told apart from one"""


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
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

    def types(self, gguf, to):
        """a finished file's types, as lines the gate can read"""
        core.python("plan_gate.py", ["types", gguf, to], os.path.join(self.logs, "gate-types.log"), self.env)
        return to

    def plan(self, ref, im, plan, lines, prices, rival, texts, chunks, ctx):
        """checks 1 and 2. texts: {"plan" | "seen" | "judge": {name: file}}. -> gate.json, where "stopped" is set for a plan that would not win"""
        to = self.types(rival, os.path.join(self.logs, "gate-rival.lines"))
        now, old = digest([lines, prices, to, *texts["plan"].values(), *texts["seen"].values(), *texts["judge"].values()]) + f" {chunks}x{ctx}", self.p("inputs.txt")
        before = None
        if os.path.isfile(old):
            with open(old, encoding="utf-8") as f:
                before = f.read()
        if before != now:   # another plan's answers say nothing about this one
            shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir, exist_ok=True)
        with open(old, "w", encoding="utf-8") as f:
            f.write(now)
        same_file(plan, self.p("files", "PLAN.gguf"))
        named = lambda k: [f"{n}={f}" for n, f in texts[k].items()]
        self.call("run", "--ref", ref, "--imatrix", im, "--llama", self.bin, "--offload", "", "--err", prices, "--types", lines, "--rival", to, "--rival-file", rival,
                  "--chunks", chunks, "--ctx", ctx, "--plan-text", *named("plan"), "--seen-text", *named("seen"), "--judge-text", *named("judge"))
        return self.read()

    def trial(self, ref, hess):
        """check 3: the rounding, on three layers"""
        self.call("trial", "--ref", ref, "--llama", self.bin, "--offload", "", "--hess", hess)
        return self.read()

    def require(self, lines, anyway):
        """right before the full rounding: only the plan that passed goes on"""
        if self.call("require", "--types", lines, *(["--override", ANYWAY] if anyway else [])):
            raise core.StepFailed(f"wicktrim: the plan to round is not the one that was checked. Full log: {os.path.join(self.logs, 'gate-require.log')}")

    @staticmethod
    def read_types(lines):
        with open(lines, encoding="utf-8") as f:
            return {n.strip("^$").replace("\\", ""): t.upper() for n, _, t in (l.strip().rpartition("=") for l in f) if n}

    def clean(self):
        shutil.rmtree(self.p("files"), ignore_errors=True)
        shutil.rmtree(self.p("scores"), ignore_errors=True)


FIX = {"plan": "ask for another size, or give it your own prompts so the plan fits your work",
       "forecast": "ask for a bigger size", "text": "the test text shares passages with the text the plan read: use other files in the --text folder"}


def plain(why):
    """plan_gate's lines in the words of the report"""
    return [w.replace("wiki:", "Wikipedia:").replace(" MORE ", " more ") for w in why]


def reasons(d, rival):
    """what a person reads when the run stops"""
    s = d["stopped"]
    head = {"plan": f"Stopped before the slow part: this plan would not beat {rival}.",
            "forecast": f"Stopped before the slow part: even with better rounding this file would not beat {rival}."}.get(s["check"], "Stopped before the slow part.")
    return "\n".join([head, *(f"  - {w}" for w in plain(s["why"])), f"What you can do: use {rival}, or {FIX[s['check']]}." if s["check"] != "text" else f"What you can do: {FIX['text']}.",
                      "To make the file anyway, give the same command with --anyway. Everything measured so far is kept."])
