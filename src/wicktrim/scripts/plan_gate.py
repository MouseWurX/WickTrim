#!/usr/bin/env python3
"""The gate before a full run: every part tested, and this exact plan ahead of the rivals' real files. There is no way past it.

    plan_gate.py run     --out GATE --ref REF.gguf --imatrix IM.gguf --llama BIN --sweep SWEEP --prices prices.tsv --types plan.lines
                         --rival-file RIVAL.gguf [...] [--rival-eye ITS-MMPROJ.gguf ... --read-eye EYE-32.gguf --judge-pictures Q.looks --seen-pictures Q.looks ...]
                         --seen-text FILE-NAME=FILE ... --judge-text wiki=FILE code=FILE
    plan_gate.py trial   --out GATE --ref REF.gguf --llama BIN --hess DIR
    plan_gate.py require --out GATE --ref REF.gguf --types plan.lines

Our first 3-bit Glimmer file cost a full run and came out behind another maker's file of the same size, and eight Dory2 files planned from
calculated prices came out 2 to 4 times worse than another maker's. Three checks, cheapest first:

 1 parts. part_sweep.py counts, from the model's own file and the raw scores, that every part was tested alone at every size, that the prices are
   what those tests measured, and that this plan names every matrix at a size it was tested at. One missing test stops it.
 2 plan. The plan, with llama.cpp's ordinary rounding, must win against every rival's real, finished file: clearly overall, and not worse on ANY judge text (keep_rule.py). The plan's file may
   be at most 1% bigger than a rival's. It may be smaller by any amount: that gets it no help, it has to win all the same. The judge texts must be code and something that is not code (one text's name has `code` in it), which nothing was
   planned, priced or rounded on: name everything that was with --seen-text, and it refuses texts that share passages.
   For a model that can see, a file is the model and its picture reader together: both count for the size, and there is one more judge text, questions about
   pictures that nothing was planned on.
 3 trial. Our rounding on three layers alone must lower the drift by 2% on EVERY judge text.

iq_round.py asks this gate itself (`allow`), so no file is rounded that has not passed 1 and 2, and no more than the trial's three layers before
it has passed 3. Everything is worked out again from the scores each time: a "passed" written into gate.json by hand says nothing.

Every result is in GATE/gate.json as soon as it exists, and a stopped run goes on where it was. The exit code is 0 for a pass, 3 for a stop and 1
when something broke."""

import argparse, hashlib, json, math, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import keep_rule  # noqa: E402
import part_sweep  # noqa: E402
import words  # noqa: E402
from cores import cores  # noqa: E402

NAME = re.compile(r"blk\.(\d+)\.(.+)\.weight$")
# the types iq_round.py works on
ROUNDS = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q2_0", "IQ4_NL", "MXFP4", "Q5_0", "Q4_K", "Q5_K", "Q6_K")
STOP = 3
# what it takes to beat a rival's file is in keep_rule.py. None of these is a setting
GAIN = 0.02  # how much the rounding must take off on three layers, on every text
SAME = 0.01  # how much bigger than a rival's file ours may be. Smaller is always fair: it has to win all the same
SHARED = 0.01  # passages a judge text may have in common with a text that was planned on: a licence header, no more
WORDS = 65536  # word pieces scored a text, at least


def say(*x):
    print(*x, flush=True)


# --- reading -----------------------------------------------------------------------------------------------------------


def read_lines(path):
    """{weight: TYPE} from llama-quantize's --tensor-type-file lines"""
    out = {}
    for l in open(path, encoding="utf-8"):
        m = re.fullmatch(r"\^?(.+?)\$?=(\w+)", l.strip())
        if m:
            out[m[1].replace("\\", "")] = m[2].upper()
    if not out:
        sys.exit(f"plan_gate: no types in {path}")
    return out


def write_lines(path, types):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines("^" + re.escape(n).replace("\\_", "_") + "$=" + t.lower() + "\n" for n, t in types.items())


def read_kld(path):
    """{file: (KLD, margin)}"""
    out = {}
    if os.path.isfile(path):
        for l in open(path, encoding="utf-8"):
            f = l.rstrip("\n").split("\t")
            if l.strip() and l[0] != "#" and len(f) >= 3:
                out[f[0]] = (float(f[1]), float(f[2]))
    return out


def contents(path):
    """a rival's file by what is in it: makers replace files under the same name, at the same size"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def key_of(types):
    return hashlib.sha256("\n".join(f"{n}={t}" for n, t in sorted(types.items())).encode()).hexdigest()[:16]


# --- the verdicts ------------------------------------------------------------------------------------------------------


def ahead(ours, theirs, need):
    """(all texts ahead by `need`, [a line a text]). ours, theirs: {text: (KLD, margin)}"""
    good, why = bool(ours), []
    for t in ours:
        x = 1 - ours[t][0] / theirs[t][0] if theirs[t][0] > 0 else -1.0
        good &= x >= need and ours[t][0] == ours[t][0]
        why.append(f"{t}: {ours[t][0]:.4f} against {theirs[t][0]:.4f}, {abs(x):.1%} {'less' if x >= 0 else 'MORE'} drift" + ("" if x >= need else f" (needs {need:.0%} less)"))
    return good, why


def beats(ours, theirs):
    """keep_rule's answer for the plan against one rival's file -> (yes or no, [a line a text, and one for all together])"""
    if not ours or set(ours) - set(theirs):
        return False, ["it was not scored on the same texts"]
    j, why = keep_rule.judged(ours, {t: theirs[t] for t in ours}), []
    for t, x in j["texts"].items():
        off = 1 - x["ratio"]
        why.append(f"{t}: {ours[t][0]:.4f} against {theirs[t][0]:.4f}, " + (f"{abs(off):.1%} {'less' if off >= 0 else 'MORE'} drift" if off > -math.inf else "no usable score") +
                   {"lost": " (worse, by more than the noise)", "unsure": f" (more than {keep_rule.SLACK:.0%} behind, though within the noise)"}.get(x["state"], ""))
    return j["keep"], why + [keep_rule.said(j)]


def overlap(judge, plan, words=12, most=4_000_000):
    """share of the judge text's 12-word passages that a planning text also has"""

    def passages(path, step, scored=False):
        t = open(path, encoding="utf-8", errors="replace").read()
        if str(path).endswith(".json") and (L := json.loads(t)) and isinstance(L[0], dict):  # chats: only the assistant's words are scored, and tools send the same phrases back in all of them
            t = "\n".join(m["content"] for c in L for m in c["messages"] if m["role"] == "assistant" or not scored)
        w = re.findall(r"\w+", t[:most])
        return {" ".join(w[i : i + words]) for i in range(0, max(len(w) - words, 0), step)}

    j = passages(judge, words, scored=True)
    return len(j & passages(plan, 1)) / len(j) if j else sys.exit(f"plan_gate: {judge} is empty")


# --- the run -----------------------------------------------------------------------------------------------------------


class Gate:
    def __init__(self, out):
        self.dir, self.path = os.path.abspath(out), os.path.join(os.path.abspath(out), "gate.json")
        os.makedirs(self.dir, exist_ok=True)
        self.d = json.load(open(self.path, encoding="utf-8")) if os.path.isfile(self.path) else {}

    def p(self, *x):
        return os.path.join(self.dir, *x)

    def keep(self, **what):
        self.d.update(what)
        with open(self.path + ".part", "w", encoding="utf-8") as f:
            json.dump(self.d, f, indent=1)
        os.replace(self.path + ".part", self.path)

    def stop(self, check, why, fix):
        self.keep(stopped={"check": check, "why": why, "fix": fix})
        say("\n" + "=" * 100 + f"\nGATE: STOP. The {check} check failed, so nothing more is spent on this plan.")
        for w in why:
            say("  " + w)
        say(f"What to do: {fix}\nSaved: {self.path}\n" + "=" * 100)
        sys.exit(STOP)


def do(cmd, log, env=None):
    with open(log, "a", encoding="utf-8") as f:
        if subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env).returncode:
            f.flush()
            say("".join(open(log, encoding="utf-8", errors="replace").readlines()[-6:]))
            sys.exit(f"plan_gate: {os.path.basename(str(cmd[1] if 'python' in str(cmd[0]) else cmd[0]))} failed, see {log}")


def program(folder, name):
    return os.path.join(folder, name + (".exe" if os.name == "nt" else ""))


def python(script, *args):
    return [sys.executable, os.path.join(HERE, script), *args]


class Tools:
    def __init__(self, g, a):
        self.g, self.ref, self.bin, self.reader, self.cut, self.exact = g, a.ref, a.llama, a.reader, a.cut, a.read_ref or a.ref
        self.eyes, self.eye = getattr(a, "eyes", {}), getattr(a, "read_eye", None)   # {file's name: its picture reader}. A file without one gets the full one
        for x in ("files", "scores"):
            os.makedirs(g.p(x), exist_ok=True)
        self.how = ["-c", a.ctx, "--chunks", a.chunks, *a.offload.split()]
        self.env = {**os.environ}
        if os.name != "nt":
            self.env["LD_LIBRARY_PATH"] = a.llama + ":" + os.environ.get("LD_LIBRARY_PATH", "")

    def measure(self, d, text, name, file, cut=None):
        """one file on one text. The full model's odds are saved once: by llama-perplexity from the plain text, or by our reader for words that are cut
        already (words.py: a chat model's own turn). llama-perplexity scores the finished files either way, and reads the words from the saved odds"""
        os.makedirs(d, exist_ok=True)
        how = self.how
        if cut:  # long chats are cut into fewer and longer pieces
            k, n = words.load(cut)[0].shape
            how = ["-c", n, "--chunks", k, *self.how[4:]]
        exe, base, log = program(self.bin, "llama-perplexity"), os.path.join(d, "base.kld"), os.path.join(d, f"kld-{name}.log")
        if not os.path.isfile(base):
            if cut:
                do([self.reader, "--ref", self.exact, "--words", f"text={cut}", "--base", base + ".part", "--threads", cores()], os.path.join(d, "base.log"), self.env)
            else:
                do([exe, "-m", self.ref, "-f", text, *self.how, "--kl-divergence-base", base + ".part"], os.path.join(d, "base.log"), self.env)
            os.replace(base + ".part", base)
        for _ in range(2):  # llama-perplexity can end before its log thread has written the last lines
            if os.path.exists(log):
                os.remove(log)
            do([exe, "-m", file, *how, "--kl-divergence-base", base, "--kl-divergence"], log, self.env)
            said = open(log, encoding="utf-8", errors="replace").read()
            k = re.search(r"Mean\s+KLD:\s+(-?[\d.]+)\s+±\s+([\d.]+)", said)
            if k:
                top = re.search(r"Same top p:\s+([\d.]+)", said)
                with open(os.path.join(d, "kld.tsv"), "a", encoding="utf-8") as f:
                    x = words.scored(cut) if cut else 1
                    f.write(f"{name}\t{float(k[1]) * x:.6f}\t{float(k[2]) * x:.6f}\t{min(100, float(top[1]) * x) if top else ''}\n")
                return

    def look(self, d, looks, name, file):
        """one file, with its own picture reader, on questions about pictures"""
        os.makedirs(d, exist_ok=True)
        odds, one, log = os.path.join(d, "base.kld"), os.path.join(d, f"look-{name}.tsv"), os.path.join(d, f"look-{name}.log")
        go = [self.reader, "--pictures", f"{part_sweep.PICTURES}={looks}", "--threads", cores()]
        if not os.path.isfile(odds):
            do([*go, "--ref", self.exact, "--mmproj", self.eye, "--keep-odds", odds + ".part"], os.path.join(d, "base.log"), self.env)
            os.replace(odds + ".part", odds)
        if os.path.exists(one):
            os.remove(one)
        do([*go, "--ref", file, "--mmproj", self.eyes.get(name) or self.eye, "--against", odds, "--as", name, "--out", one], log, self.env)
        k, m, top = open(one, encoding="utf-8").read().split("\t")[2:5]
        with open(os.path.join(d, "kld.tsv"), "a", encoding="utf-8") as f:
            f.write(f"{name}\t{float(k):.6f}\t{float(m):.6f}\t{top}\n")

    def score(self, role, texts, files):
        """files: {name: path} -> {name: {text: (KLD, margin)}}. All files on one text, then the next text"""
        out = {n: {} for n in files}
        for t, f in texts.items():
            d = self.g.p("scores", f"{role}-{t}")
            for name, file in files.items():
                if name not in read_kld(os.path.join(d, "kld.tsv")):
                    self.look(d, f, name, file) if t == part_sweep.PICTURES else self.measure(d, f, name, file, self.cut.get(t))
                r = read_kld(os.path.join(d, "kld.tsv"))
                if name in r:
                    out[name][t] = r[name]
                    continue
                os.remove(os.path.join(d, "base.kld"))  # a full disk leaves it cut short, and llama.cpp doesn't call that an error
                sys.exit(f"plan_gate: no score for {name} on {t}, see {d}. {shutil.disk_usage(d).free / 1e9:.0f} GB of disk is free, and the full model's odds take 5 to 10 GB a text. Make room if it is less, then run this again")
            if os.path.isfile(base := os.path.join(d, "base.kld")):  # 5 to 20 GB, and the next text needs the room. A volume's limit doesn't show in the system's count of free bytes
                os.remove(base)
        for name, s in out.items():
            say(f"  {name}: " + ", ".join(f"{t} {k:.5f} +-{m:.5f}" for t, (k, m) in s.items()))
        return out

    def mix(self, base, out, other, names):
        rx = "^(" + "|".join(re.escape(n) for n in names) + ")$"
        do(python("gguf_mix.py", base, out + ".part", "--take", f"{other}={rx}"), self.g.p("mix.log"), self.env)
        os.replace(out + ".part", out)


def texts(items):
    out = dict(x.split("=", 1) for x in items)
    for f in out.values():
        os.path.isfile(f) or sys.exit(f"plan_gate: no text {f}")
    return out


def file_types(path):
    """{matrix: TYPE} of a finished file"""
    return {n: t for n, (w, r, d, t) in part_sweep.tensors(path).items() if d > 1}


def sweep_of(d, lines):
    """what part_sweep.py wants to know, from what `run` was given"""
    return argparse.Namespace(ref=d["ref"], imatrix=d["imatrix"], dir=d["sweep"], prices=d["prices"], lines=lines)


def won(d):
    """does the plan beat every rival's file, by the scores themselves? -> (yes or no, [why])"""
    j, why, good = d.get("judge", {}), [], bool(d.get("judge", {}).get("rivals"))
    for n, r in j.get("rivals", {}).items():
        x, lines = beats(j["ours"], r["scores"])
        same = not too_big(j["bytes"], r["bytes"])
        why += [f"{n}, {l}" for l in lines] + ([] if same else [f"{n} is {r['bytes'] / 1e9:.2f} GB, ours {j['bytes'] / 1e9:.2f}: over 1% bigger"])
        good &= x and same
    if x := lost_texts(j.get("ours", {}), d.get("sweep")):
        good, why = False, why + [f"it was not judged on {x}"]
    return good, why or ["the plan was never held against a rival's real file"]


def too_big(ours, theirs):
    return ours / theirs - 1 > SAME


def lost_texts(names, sweep=None):
    """the texts that every sweep is read on and these are not. A win must be shown on all of them, and on pictures if the model can see"""
    return ", ".join(t for t in (*part_sweep.TEXTS, *([part_sweep.PICTURES] if sweep and part_sweep.asked(sweep).get("eye") else [])) if t not in names)


def shown(looks):
    """the pictures of these questions, by content"""
    return {hashlib.sha256(open(p, "rb").read()).hexdigest() for f in looks for p, _, _ in words.load_looks(f)}


def by_name(files):
    """{name: file}: scores go by name, so two files of one name would be read as one"""
    d = {os.path.basename(f)[: -len(".gguf")]: os.path.abspath(f) for f in files}
    if len(d) < len({os.path.abspath(f) for f in files}):
        sys.exit("plan_gate: two rival files have the same name. Rename one, so that both are read")
    return d


def cmd_run(a):
    g, plan = Gate(a.out), read_lines(a.types)
    judge, seen = texts(a.judge_text), texts(a.seen_text)
    eye = part_sweep.asked(a.sweep).get("eye")
    if bool(eye) != bool(a.judge_pictures) or eye and not (a.reader and a.read_eye and a.seen_pictures):
        sys.exit("plan_gate: a model that can see is judged on pictures too: --judge-pictures, --seen-pictures, --read-eye and --reader" if eye else "plan_gate: --judge-pictures, but the sweep knows no picture reader")
    if x := lost_texts([*judge, *([part_sweep.PICTURES] if eye else [])], a.sweep):
        sys.exit(f"plan_gate: no judge text for {x}")
    if a.chunks * a.ctx < WORDS:
        sys.exit(f"plan_gate: judge on {WORDS} word pieces a text or more")
    a.cut = texts(a.judge_words)
    if a.cut and (set(a.cut) != set(judge) or not a.reader):
        sys.exit("plan_gate: --judge-words wants every judge text, and --reader")
    for t, f in a.cut.items():
        if (n := words.load(f)[0].shape)[0] * n[1] < a.chunks * a.ctx or n[1] < a.ctx:
            sys.exit(f"plan_gate: {f} holds {n[0]} pieces of {n[1]} words, less than {a.chunks} of {a.ctx}")
    rivals = by_name(a.rival_file)
    if lost := [f for f in rivals.values() if not (os.path.isfile(f) and f.endswith(".gguf"))]:
        sys.exit(f"plan_gate: no finished rival file {lost[0]}")
    if a.rival_eye and len(a.rival_eye) != len(rivals):
        sys.exit("plan_gate: --rival-eye wants one picture reader for each rival file, in the same order")
    a.eyes = dict(zip(rivals, map(os.path.abspath, a.rival_eye or [eye] * len(rivals)))) if eye else {}
    if lost := [f for f in a.eyes.values() if not os.path.isfile(f)]:
        sys.exit(f"plan_gate: no picture reader {lost[0]}")
    given = {"ref": os.path.abspath(a.ref), "imatrix": os.path.abspath(a.imatrix), "sweep": os.path.abspath(a.sweep), "prices": os.path.abspath(a.prices)}
    key = hashlib.sha256(json.dumps([key_of(plan), {n: contents(f) for n, f in rivals.items()}, *([{n: contents(f) for n, f in a.eyes.items()}] if eye else []), a.chunks, a.ctx, sorted(judge),
                                     *[hashlib.sha256(open(f, "rb").read()).hexdigest() for f in [a.prices, *judge.values(), *seen.values(), *a.cut.values(), *([a.judge_pictures] if eye else [])]]]).encode()).hexdigest()[:16]  # fmt: skip
    if g.d.get("key", key) != key:
        sys.exit(f"plan_gate: {g.dir} holds the gate of another plan, rival, table or text. Use a new --out")
    g.d.pop("stopped", None)
    g.keep(key=key, plan={"key": key_of(plan)}, **given)

    say("gate 1 of 3, parts: was everything tested?")
    try:
        part_sweep.cover(sweep_of(g.d, a.types))
    except SystemExit:
        g.stop("parts", ["see the count above"], "run the missing tests: part_sweep.py")
    write_lines(g.p("plan.lines"), plan)

    shared = {f"{j} and {p}": overlap(judge[j], f) for j in judge for p, f in seen.items()}
    g.keep(overlap=shared)
    if bad := {k: v for k, v in shared.items() if v > SHARED}:
        g.stop("text", [f"{k} share {v:.1%} of their passages" for k, v in bad.items()], "judge on text that nothing was planned, priced or rounded on")

    if eye and (both := shown([a.judge_pictures]) & shown(a.seen_pictures)):
        g.stop("text", [f"{len(both)} pictures were read before"], "judge on pictures that nothing was planned or priced on")

    say("gate 2 of 3, plan: ours, with ordinary rounding, against the rivals' real files, on text nothing was planned on")
    tool, ours, our_eye = Tools(g, a), g.p("files", "PLAN.gguf"), g.p("files", "PLAN-eye.gguf")
    E = part_sweep.eye_of(a.sweep)
    own, own_eye = part_sweep.apart(plan, E)
    if eye:
        write_lines(g.p("own.lines"), own), write_lines(g.p("eye.lines"), own_eye)
        a.eyes["PLAN"] = our_eye
        if not os.path.isfile(our_eye):
            do([program(a.llama, "llama-quantize"), "--imatrix", part_sweep.asked(a.sweep)["eye_imatrix"], "--tensor-type-file", g.p("eye.lines"), eye, our_eye + ".part", "Q8_0", a.threads], g.p("write.log"), tool.env)
            os.replace(our_eye + ".part", our_eye)
    if not os.path.isfile(ours):
        do([program(a.llama, "llama-quantize"), "--imatrix", a.imatrix, "--tensor-type-file", g.p("own.lines" if eye else "plan.lines"), *a.extra.split(), a.ref, ours + ".part", "Q8_0", a.threads], g.p("write.log"), tool.env)
        os.replace(ours + ".part", ours)
    wrote = {**file_types(ours), **(file_types(our_eye) if eye else {})}
    if x := [n for n, t in plan.items() if n in wrote and norm(wrote[n]) != norm(t)]:
        sys.exit(f"plan_gate: {ours} does not hold the plan: {x[0]} is {wrote[x[0]]}")
    size = lambda n, f: os.path.getsize(f) + (os.path.getsize(a.eyes[n]) if eye else 0)   # the model and its picture reader
    j = {"bytes": size("PLAN", ours), "rivals": {n: {"bytes": size(n, f)} for n, f in rivals.items()}}
    judge = {**judge, **({part_sweep.PICTURES: a.judge_pictures} if eye else {})}
    if x := [n for n, r in j["rivals"].items() if too_big(j["bytes"], r["bytes"])]:
        g.stop("size", [f"{n} is {j['rivals'][n]['bytes'] / 1e9:.3f} GB, ours {j['bytes'] / 1e9:.3f}" for n in x], "plan at the rival's size: a win with a bigger file says nothing")
    for n, r in j["rivals"].items():
        if j["bytes"] / r["bytes"] - 1 < -SAME:
            say(f"  our file is {1 - j['bytes'] / r['bytes']:.1%} smaller than {n}. It gets no help for that")
    s = tool.score("judge", judge, {"PLAN": ours, **rivals})
    j["ours"] = s["PLAN"]
    for n in rivals:
        j["rivals"][n]["scores"] = s[n]
    g.keep(judge=j, judge_text=judge, judge_words=a.cut, reader=a.reader, read_ref=a.read_ref, read_eye=a.read_eye, file=ours, chunks=a.chunks, ctx=a.ctx)
    good, why = won(g.d)
    for w in why:
        say("  " + w)
    if not good:
        g.stop("plan", why, "change the plan; the rounding is not there to make up for a worse layout")
    say(f"GATE 1 and 2 PASSED. Next: plan_gate.py trial (its layers: {' '.join(map(str, trial_layers(plan)))})")


def norm(t):
    return {"Q4_K_M": "Q4_K", "Q5_K_M": "Q5_K", "Q3_K_M": "Q3_K"}.get(t.upper(), t.upper())


def trial_layers(types):
    """the middle layer of each third, of the layers that have something to round"""
    layer = lambda ts: sorted({int(NAME.match(n)[1]) for n, t in types.items() if NAME.match(n) and (not ts or t in ts)})
    L = layer(ROUNDS) or layer(())
    return sorted({L[len(L) * k // 6] for k in (1, 3, 5)})


def cmd_layers(a):
    L = trial_layers(read_lines(a.types))
    print(r"^blk\.(" + "|".join(map(str, L)) + r")\." if a.regex else " ".join(map(str, L)))


def cmd_trial(a):
    g = Gate(a.out)
    if not won(g.d)[0]:
        sys.exit("plan_gate: the plan has not passed `run` yet")
    a.chunks, a.ctx, a.cut, a.reader, a.read_ref = g.d["chunks"], g.d["ctx"], g.d.get("judge_words", {}), g.d.get("reader"), g.d.get("read_ref")
    a.read_eye = g.d.get("read_eye")
    tool, judge, types = Tools(g, a), texts(f"{k}={v}" for k, v in g.d["judge_text"].items()), read_lines(g.p("plan.lines"))
    L = trial_layers(types)
    rx = r"^blk\.(" + "|".join(map(str, L)) + r")\..*weight$"
    g.d.pop("stopped", None)
    say(f"gate 3 of 3, rounding: layers {' '.join(map(str, L))} alone, the rest of the model as it is")
    rounded = g.p("files", "rounded.gguf")
    rep = g.p("round.json")
    if not (os.path.isfile(rounded) and os.path.isfile(rep)):
        do(python("iq_round.py", "--gate", g.dir, "--ref", a.ref, "--file", g.d["file"], "--hess", a.hess, "--out", rounded, "--match", rx, "--report", rep, *a.round.split()), g.p("round.log"), tool.env)
    done = [t["name"] for t in json.load(open(rep, encoding="utf-8"))["tensors"]]
    if not {int(NAME.match(n)[1]) for n in done} >= set(L):
        sys.exit(f"plan_gate: the rounding did not touch every one of the layers {L}: see {g.p('round.log')}")
    r = {}
    for n, src in (("TRIAL-ORDINARY", g.d["file"]), ("TRIAL-ROUNDED", rounded)):
        f = g.p("files", n + ".gguf")
        have = {t: read_kld(g.p("scores", f"judge-{t}", "kld.tsv")) for t in judge}
        if not all(n in h for h in have.values()):
            tool.mix(a.ref, f, src, done)
        r[n] = tool.score("judge", judge, {n: f})[n]
        if os.path.exists(f):
            os.remove(f)
    good, why = ahead(r["TRIAL-ROUNDED"], r["TRIAL-ORDINARY"], GAIN)
    g.keep(trial={"layers": L, "rounded": r["TRIAL-ROUNDED"], "ordinary": r["TRIAL-ORDINARY"], "why": why})
    for w in why:
        say("  " + w)
    if not good:
        g.stop("rounding", why, "change the rounding or the text it learns from, or publish the plan with ordinary rounding")
    say("GATE PASSED: parts, plan and rounding")


def allow(folder, ref, types, layers=None):
    """may these weights be rounded? ref: the model the rounding reads. types: {matrix: TYPE} of the file or the plan. layers: the only ones to be
    rounded, if not all. Counts the tests again and works the win out again. Stops (exit 3) with what is missing"""
    p = os.path.join(folder, "gate.json")
    d, why = json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}, []
    if not d.get("sweep"):
        why.append("the gate has not been run")
    else:
        plan = read_lines(os.path.join(folder, "plan.lines"))
        E = part_sweep.eye_of(d["sweep"])   # the picture reader is a file of its own, and is not rounded
        if d["plan"]["key"] != key_of(plan) or [n for n, t in plan.items() if n in types and norm(types[n]) != norm(t)] or [n for n, t in plan.items() if n not in types and n not in E and t not in ("F32", "F16", "BF16")]:
            why.append("this is not the plan that was checked")
        if os.path.abspath(ref) != d["ref"]:
            why.append("this is not the model that was checked")
        good, said = won(d)
        why += [] if good else ["the plan has not beaten the rivals' real files", *said]
        t = d.get("trial", {})
        if not (layers is not None and set(layers) <= set(trial_layers(plan))) and not ("rounded" in t and "ordinary" in t and not lost_texts(t["rounded"], d["sweep"]) and ahead(t["rounded"], t["ordinary"], GAIN)[0]):
            why.append("the rounding has not been shown to help on every text")
        if not why:
            part_sweep.cover(sweep_of(d, os.path.join(folder, "plan.lines")))
    if why:
        say("=" * 100 + "\nGATE: STOP. Nothing is rounded:\n  " + "\n  ".join(why) + "\n" + "=" * 100)
        sys.exit(STOP)
    say("GATE: this plan passed")


def cmd_require(a):
    allow(a.out, a.ref, read_lines(a.types))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    r, t, q, l = (s.add_parser(x) for x in ("run", "trial", "require", "layers"))
    for x in (r, t, q):
        x.add_argument("--out", required=True, help="the gate's folder")
        x.add_argument("--ref", required=True)
    for x in (r, t):
        x.add_argument("--llama", required=True, help="folder with llama.cpp's programs")
        x.add_argument("--offload", default="-ngl 999", help="llama-perplexity's options for the card. '' lets llama.cpp fit the model by itself")
    r.add_argument("--imatrix", required=True)
    r.add_argument("--sweep", required=True, help="part_sweep.py's folder")
    r.add_argument("--prices", required=True, help="part_sweep.py's price table")
    r.add_argument("--rival-file", nargs="+", required=True, help="the best files others made at this size, as they were published")
    r.add_argument("--judge-text", nargs="+", required=True, metavar="NAME=FILE")
    r.add_argument("--judge-words", nargs="*", default=[], metavar="NAME=FILE.words", help="the judge texts as words.py cut them, for a model that reads text inside a chat turn")
    r.add_argument("--reader", help="part_sweep, built: it writes the full model's odds on --judge-words")
    r.add_argument("--rival-eye", nargs="*", default=[], help="the rivals' picture readers (mmproj), in the order of --rival-file. Without them, the full 16-bit one")
    r.add_argument("--read-eye", help="this model's own picture reader in full, for --reader")
    r.add_argument("--judge-pictures", help="questions about pictures with the full model's answers (words.py ask, part_sweep --answer)")
    r.add_argument("--seen-pictures", nargs="*", default=[], help="all of them that were priced or calibrated on")
    r.add_argument("--read-ref", help="the same full model in 32 bits, for --reader on a processor")
    r.add_argument("--seen-text", nargs="+", required=True, metavar="NAME=FILE", help="every text that was priced, planned, calibrated or rounded on")
    r.add_argument("--threads", type=int, default=cores())
    r.add_argument("--extra", default="", help="more llama-quantize options, e.g. '--output-tensor-type q5_k'")
    r.add_argument("--chunks", type=int, default=32)
    r.add_argument("--ctx", type=int, default=2048)
    t.add_argument("--hess", required=True, help="the input sums, at least of the layers that `layers` names")
    t.add_argument("--round", default="", help="more iq_round.py options, the same as the full run will use")
    for x in (r, q, l):
        x.add_argument("--types", required=True)
    l.add_argument("--regex", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "trial": cmd_trial, "require": cmd_require, "layers": cmd_layers}[a.cmd](a)


if __name__ == "__main__":
    main()
