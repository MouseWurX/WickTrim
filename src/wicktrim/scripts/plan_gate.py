#!/usr/bin/env python3
"""The gate before a full run: is this plan worth rounding and building? It stops the run when it is not.

    plan_gate.py run   --out GATE --ref REF.gguf --imatrix IM --llama BIN --err prices.tsv ... --types plan.lines
                       [--rival rival.lines] --plan-text wiki=FILE code=FILE --judge-text wiki=FILE code=FILE
    plan_gate.py trial --out GATE --ref REF.gguf --llama BIN --hess DIR
    plan_gate.py require --out GATE --types plan.lines [--override 'why']

Our first 3-bit Glimmer file cost a full run and came out behind another maker's file of the same size. Its prices had spent too
much on attention and too little on feed-forward, and the rounding helped on wiki text but not on code. Three cheap checks:

 1 prices. Groups of weights (front, middle and back of the model, attention or feed-forward, then each kind of matrix) are
   squeezed one step further, one group at a time, and the real KL divergence is held against what the price tables say.
   Where they disagree the tables are corrected and the plan is made again (GATE/prices-fixed.tsv). The new plan is used only
   when it measures better than the first. GATE/plan.lines is the plan to build.
   Before that, the tables' claim is held against the model: if they call our plan far better than the rival's types and the
   model does not (--far, 2 times), they are wrong in a way three thirds can't mend, and it stops there. Dory2's tables said 4.7
   times better, the model said worse: one stretch of layers was priced 100 to 300 times too high, inside a third.
 2 plan. The plan, with llama.cpp's ordinary rounding, must beat the best rival's types at the same bytes, rounded the same
   way, on EVERY judge text. Without --rival give the stock file's types there.
 3 trial. Our rounding on three layers alone must lower the drift on EVERY judge text.

The judge texts must be text that nothing was planned, priced or rounded on: `run` compares them with every --plan-text and
refuses if they share passages. Give the rounding text as a --plan-text too, or as --seen-text, which is compared but not scored.

Every result is in GATE/gate.json as soon as it exists, and a stopped run goes on where it was. The exit code is 0 for a pass, 3
for a stop and 1 when something broke. `require` goes right before the rounding: it only passes for the exact plan that passed.
--override 'why' lets a stopped plan through; the reason is kept in gate.json.
"""

import argparse, hashlib, json, math, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from bits_pick import clean_ladder, pick  # noqa: E402

NAME = re.compile(r"blk\.(\d+)\.(.+)\.weight$")
DEPTHS = ("front", "mid", "back")
# bits a weight of the types a rival may use and a price table may lack
BITS = {
    "IQ1_S": 1.5625, "IQ1_M": 1.75, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "IQ2_S": 2.5625, "Q2_K": 2.625, "IQ3_XXS": 3.0625, "IQ3_S": 3.4375, "Q3_K": 3.4375,
    "IQ4_XS": 4.25, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "Q8_0": 8.5, "Q2_0": 2.25, "MXFP4": 4.25, "IQ4_NL": 4.5, "Q4_0": 4.5, "Q4_1": 5.0,
    "Q5_0": 5.5, "Q5_1": 6.0, "F16": 16.0, "BF16": 16.0, "F32": 32.0,
}  # fmt: skip
# the types iq_round.py works on
ROUNDS = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q2_0", "IQ4_NL", "MXFP4", "Q5_0", "Q4_K", "Q5_K", "Q6_K")
STOP = 3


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


def read_err(paths):
    """{weight: {TYPE: (bytes, drift)}}"""
    out = {}
    for p in paths:
        for l in open(p, encoding="utf-8"):
            f = l.rstrip("\r\n").split("\t")
            if len(f) >= 4 and l[0] != "#" and NAME.match(f[0]):
                out.setdefault(f[0], {})[f[1].upper()] = (int(f[2]), float(f[3]))
    if not out:
        sys.exit("plan_gate: no rows in the price tables")
    return out


def outside(paths):
    """the rows of weights outside the layers (word embeddings, output layer), as they stand: the gate has no price check for them"""
    for p in paths:
        for l in open(p, encoding="utf-8"):
            f = l.rstrip("\r\n").split("\t")
            if len(f) >= 4 and l[0] != "#" and not NAME.match(f[0]):
                yield "\t".join(f[:4]) + "\n"


def read_kld(path):
    """{file: (KLD, margin)}"""
    out = {}
    if os.path.isfile(path):
        for l in open(path, encoding="utf-8"):
            f = l.rstrip("\n").split("\t")
            if l.strip() and l[0] != "#" and len(f) >= 3:
                out[f[0]] = (float(f[1]), float(f[2]))
    return out


def key_of(types):
    return hashlib.sha256("\n".join(f"{n}={t}" for n, t in sorted(types.items())).encode()).hexdigest()[:16]


# --- prices -----------------------------------------------------------------------------------------------------------


def size(opts, t):
    if t in opts:
        return opts[t][0]
    b, bits = next((opts[k][0], BITS[k]) for k in opts if k in BITS)
    return round(b / bits * BITS[t]) if t in BITS else sys.exit(f"plan_gate: unknown type {t}")


def price(opts, t):
    """a weight's drift at a type. A type the table lacks sits between its neighbours by size, on a log scale"""
    if t in opts:
        return opts[t][1]
    b, o = size(opts, t), sorted(opts.values())
    for (b0, d0), (b1, d1) in zip(o, o[1:]):
        if b0 <= b <= b1 and d0 > 0 and d1 > 0:
            w = (b - b0) / (b1 - b0)
            return math.exp((1 - w) * math.log(d0) + w * math.log(d1))
    sys.exit(f"plan_gate: the price table can't tell what {t} costs")


def lower(opts, t):
    """one clear step down: the biggest priced type with at most 70% of the bytes, or the smallest there is"""
    b = size(opts, t)
    under = [k for k, (x, _) in opts.items() if x <= 0.7 * b]
    low = max(under, key=lambda k: opts[k][0]) if under else min(opts, key=lambda k: opts[k][0])
    return low if opts[low][0] < b else t


def half(kind):
    return "experts" if "_exps" in kind else "attn" if kind.startswith("attn") else "ffn" if kind.startswith("ffn") else "other"


class Groups:
    """the weights split two ways: by depth and half (front-attn ...) and by kind (ffn_down ...)"""

    def __init__(self, names, cuts=None):
        layers = sorted({int(NAME.match(n)[1]) for n in names})
        a, b = cuts or (layers[len(layers) // 3], layers[2 * len(layers) // 3])
        self.cell = {}
        for n in names:
            m = NAME.match(n)
            self.cell[n] = (f"{DEPTHS[(int(m[1]) >= a) + (int(m[1]) >= b)]}-{half(m[2])}", m[2])

    def of(self, group):
        return [n for n, c in self.cell.items() if group in c]

    def worth_measuring(self, T, types, share=0.03):
        """groups with at least 3% of the bytes. A kind that is all of its half says nothing the depths don't"""
        b = {n: size(T[n], types[n]) for n in self.cell}
        whole, kinds = sum(b.values()), {}
        for _, k in self.cell.values():
            kinds.setdefault(half(k), set()).add(k)
        ds = sorted({c[0] for c in self.cell.values()}, key=lambda g: (g.split("-")[1], DEPTHS.index(g.split("-")[0])))
        ks = sorted({c[1] for c in self.cell.values() if len(kinds[half(c[1])]) > 1})
        return [g for g in ds + ks if sum(b[n] for n in self.of(g)) >= share * whole]


def said(T, base, low):
    """{weight: drift the tables add when it goes from base to low}"""
    return {n: price(T[n], low[n]) - price(T[n], base[n]) for n in T}


def fit(cells, real):
    """{cell: factor} so that the prices, times the factors, add up to every measured group: by depth, then by kind, again until
    it settles, ending on the depths (the bigger and better measured groups). What was not measured keeps its neighbours' factor"""
    f = {c: 1.0 for c in cells}
    tot = lambda i, g: sum(cells[c] * f[c] for c in cells if c[i] == g)

    def scale(i, g, x):
        for c in cells:
            if c[i] == g:
                f[c] *= x

    seen = [real[g] / tot(0, g) for g in {c[0] for c in cells} if g in real and tot(0, g) > 0]
    middle = math.exp(sum(map(math.log, seen)) / len(seen))
    for g in {c[0] for c in cells} - set(real):
        scale(0, g, middle)
    for h in {half(c[1]) for c in cells}:
        ds = [g for g in {c[0] for c in cells if half(c[1]) == h} if g in real and tot(0, g) > 0]
        ks = [k for k in {c[1] for c in cells if half(c[1]) == h} if k in real and tot(1, k) > 0]
        for _ in range(200 if len(ks) > 1 else 1):
            for g in ds:
                scale(0, g, real[g] / tot(0, g))
            if len(ks) > 1:
                now, a, b = {k: tot(1, k) for k in ks}, sum(real[k] for k in ks), sum(tot(1, k) for k in ks)
                for k in ks:
                    scale(1, k, (real[k] / a) / (now[k] / b))
        for g in ds:
            scale(0, g, real[g] / tot(0, g))
    return f


def check_prices(T, base, low, G, scores, name="PLAN", off=1.3, small=0.05):
    """scores: {text: {file: (KLD, margin)}}, with the base file's row called `name`. -> (rows, {cell: factor}, [groups that disagree])

    Only the split matters for a plan, so each text's measured costs are first put on the tables' total. A group disagrees when even
    the near edge of its margin is `off` times too high or too low; groups under `small` of the total don't count."""
    one, rows, sums, bad = said(T, base, low), [], {}, []
    groups = sorted({g for k in scores.values() for g in k if G.of(g)}, key=lambda g: ("-" not in g, g))
    pred = {g: sum(one[n] for n in G.of(g)) for g in groups}
    cells = {}
    for n, d in one.items():
        cells[G.cell[n]] = cells.get(G.cell[n], 0.0) + d
    cells = {c: d for c, d in cells.items() if d > 0}
    for text, k in scores.items():
        b, pm = k[name]
        got = {g: k[g][0] - b for g in groups if g in k and pred[g] > 0}
        up = {g: v for g, v in got.items() if "-" in g and v > 0}
        if not up:
            sys.exit(f"plan_gate: squeezing the groups changed nothing on {text}: the measurement is not to be trusted")
        # a cost lost in the noise counts as a twentieth of what the tables say, on the scale the measurements have
        unit = sum(up.values()) / sum(pred[g] for g in got if "-" in g)
        real = {g: max(v, 0.05 * unit * pred[g]) for g, v in got.items()}
        for c, v in fit(cells, real).items():
            sums.setdefault(c, []).append(v / b)  # in units of the plan's own drift, so the texts can be averaged
        deep = [g for g in real if "-" in g]
        s = sum(pred[g] for g in deep) / sum(real[g] for g in deep)
        for g in real:
            m = math.hypot(k[g][1], pm) * s
            a, p, whole = real[g] * s, pred[g], sum(pred[x] for x in deep)
            wrong = max(a, p) >= small * whole and ((a - m) > off * p or (a + m) < p / off)
            rows.append({"text": text, "group": g, "said": p, "measured": real[g], "ratio": a / p, "disagrees": wrong})
            if wrong and g not in bad:
                bad.append(g)
    f = {c: sum(v) / len(v) for c, v in sums.items()}
    top = max(f.values())
    return rows, {c: v / top for c, v in f.items()}, bad


def jumps(T, times=20):
    """neighbouring layers whose summed prices, at the smallest type they share, are `times` apart: [(half, layer, layer, how many times)]"""
    kinds, out = {}, []
    for n, opts in T.items():
        m = NAME.match(n)
        kinds.setdefault((half(m[2]), m[2]), {})[int(m[1])] = opts
    for h in sorted({k[0] for k in kinds}):
        mine = [v for k, v in kinds.items() if k[0] == h]
        L = sorted({l for v in mine for l in v})
        for a, b in zip(L, L[1:]):
            both = [(v[a], v[b]) for v in mine if a in v and b in v]
            t = [set(x) & set(y) for x, y in both]
            if not both or not all(t):
                continue
            low = [min(s, key=lambda k: x[k][0]) for s, (x, _) in zip(t, both)]
            pa, pb = (sum(o[i][k][1] for o, k in zip(both, low)) for i in (0, 1))
            if pa > 0 and pb > 0 and max(pa / pb, pb / pa) >= times:
                out.append((h, a, b, max(pa / pb, pb / pa)))
    return out


def claim(T, plan, rival, scores, far=2.0):
    """what the tables say of our plan against the rival's types, and what the model says. scores: {text: {"PLAN": (KLD, margin), "RIVAL": ..}}
    -> (tables' ratio, measured ratio, are they too far apart?)"""
    ends = lambda o, t: t if between(o, t) else (min if size(o, t) < min(b for b, _ in o.values()) else max)(o, key=lambda k: o[k][0])
    c = lambda types: sum(price(T[n], ends(T[n], t)) for n, t in types.items() if n in T)
    said_ = c(plan) / c(rival)
    real = math.exp(sum(math.log(k["PLAN"][0] / k["RIVAL"][0]) for k in scores.values()) / len(scores))
    return said_, real, real > far * said_ and real > 1


def corrected(T, G, factors, types=()):
    """the tables with every weight's drift times its cell's factor, plus the in-between types a rival uses and we had not priced"""
    out = {}
    for n, opts in T.items():
        have = {**opts, **{t: (size(opts, t), price(opts, t)) for t in types if t in BITS and between(opts, t)}}
        out[n] = {t: (b, d * factors.get(G.cell[n], 1.0)) for t, (b, d) in have.items()}
    return out


def between(opts, t):
    b = [x for x, _ in opts.values()]
    return min(b) <= size(opts, t) <= max(b)


def make_plan(T, budget):
    parts = [{"name": n, "fixed": None, "ladder": clean_ladder([{"type": t, "bytes": b, "err": d} for t, (b, d) in o.items()])} for n, o in sorted(T.items())]
    used = pick(parts, budget)
    if used > budget:
        sys.exit("plan_gate: the plan does not fit its bytes")
    return {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts}


def cost(T, G, factors, types):
    return sum(price(T[n], t) * factors.get(G.cell[n], 1.0) for n, t in types.items() if n in T)


# --- the two verdicts ---------------------------------------------------------------------------------------------------


def ahead(ours, theirs, need):
    """(all texts ahead by `need`, [a line a text]). ours, theirs: {text: (KLD, margin)}"""
    good, why = bool(ours), []
    for t in ours:
        x = 1 - ours[t][0] / theirs[t][0]
        good &= x >= need
        why.append(f"{t}: {ours[t][0]:.4f} against {theirs[t][0]:.4f}, {abs(x):.1%} {'less' if x >= 0 else 'MORE'} drift" + ("" if x >= need else f" (needs {need:.0%} less)"))
    return good, why


def overlap(judge, plan, words=12, most=4_000_000):
    """share of the judge text's 12-word passages that a planning text also has"""

    def passages(path, step):
        w = re.findall(r"\w+", open(path, encoding="utf-8", errors="replace").read(most))
        return {" ".join(w[i : i + words]) for i in range(0, max(len(w) - words, 0), step)}

    j = passages(judge, words)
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
        say(f"What to do: {fix}\nSaved: {self.path}\nTo go on anyway: plan_gate.py require --override 'why'\n" + "=" * 100)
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
        self.g, self.ref, self.bin = g, a.ref, a.llama
        for x in ("files", "scores"):
            os.makedirs(g.p(x), exist_ok=True)
        self.how = ["-c", a.ctx, "--chunks", a.chunks, *a.offload.split()]
        self.env = {**os.environ}
        if os.name != "nt":
            self.env["LD_LIBRARY_PATH"] = a.llama + ":" + os.environ.get("LD_LIBRARY_PATH", "")

    def measure(self, d, text, name, file):
        """one file on one text, as kld_check.sh does it, but without a shell. The full model's odds are saved once"""
        os.makedirs(d, exist_ok=True)
        exe, base, log = program(self.bin, "llama-perplexity"), os.path.join(d, "base.kld"), os.path.join(d, f"kld-{name}.log")
        if not os.path.isfile(base):
            do([exe, "-m", self.ref, "-f", text, *self.how, "--kl-divergence-base", base + ".part"], os.path.join(d, "base.log"), self.env)
            os.replace(base + ".part", base)
        for _ in range(2):  # llama-perplexity can end before its log thread has written the last lines
            if os.path.exists(log):
                os.remove(log)
            do([exe, "-m", file, *self.how, "--kl-divergence-base", base, "--kl-divergence"], log, self.env)
            said = open(log, encoding="utf-8", errors="replace").read()
            k = re.search(r"Mean\s+KLD:\s+(-?[\d.]+)\s+±\s+([\d.]+)", said)
            if k:
                top = re.search(r"Same top p:\s+([\d.]+)", said)
                with open(os.path.join(d, "kld.tsv"), "a", encoding="utf-8") as f:
                    f.write(f"{name}\t{k[1]}\t{k[2]}\t{top[1] if top else ''}\n")
                return

    def score(self, role, texts, name, file):
        """{text: (KLD, margin)}"""
        out = {}
        for t, f in texts.items():
            d = self.g.p("scores", f"{role}-{t}")
            if name not in read_kld(os.path.join(d, "kld.tsv")):
                self.measure(d, f, name, file)
            r = read_kld(os.path.join(d, "kld.tsv"))
            if name not in r:
                sys.exit(f"plan_gate: no score for {name} on {t}, see {d}")
            out[t] = r[name]
        say(f"  {name}: " + ", ".join(f"{t} {k:.5f} +-{m:.5f}" for t, (k, m) in out.items()))
        return out

    def write(self, a, files):
        do(python("quant_many.py", a.ref, a.imatrix, self.g.p("files"), program(self.bin, "llama-quantize"), a.threads,
                  *(["--extra", *a.extra.split()] if a.extra else []), *[x for n in files for x in ("--file", f"{n}={self.g.p(n + '.lines')}")]), self.g.p("write.log"), self.env)  # fmt: skip

    def mix(self, base, out, other, names):
        rx = "^(" + "|".join(re.escape(n) for n in names) + ")$"
        do(python("gguf_mix.py", base, out + ".part", "--take", f"{other}={rx}"), self.g.p("mix.log"), self.env)
        os.replace(out + ".part", out)


def texts(items):
    out = dict(x.split("=", 1) for x in items)
    for f in out.values():
        os.path.isfile(f) or sys.exit(f"plan_gate: no text {f}")
    return out


def cmd_run(a):
    g, T = Gate(a.out), read_err(a.err)
    plan, planning, judge, seen = read_lines(a.types), texts(a.plan_text), texts(a.judge_text), texts(a.seen_text)
    rest = {n: t for n, t in plan.items() if n not in T}  # weights nobody priced: the same in every file
    plan = {n: plan.get(n) or sys.exit(f"plan_gate: {a.types} has no type for {n}") for n in T}
    rival = read_lines(a.rival)
    if lost := [n for n in T if n not in rival]:
        sys.exit(f"plan_gate: {a.rival} has no type for {len(lost)} weights, e.g. {lost[0]}")
    rival = {n: rival[n] for n in T}
    key = hashlib.sha256(json.dumps([key_of(plan), key_of(rival), a.chunks, a.ctx, a.lead, a.off, sorted(planning), sorted(judge),
                                     *[hashlib.sha256(open(f, "rb").read()).hexdigest() for f in [*a.err, *planning.values(), *judge.values(), *seen.values()]]]).encode()).hexdigest()[:16]  # fmt: skip
    if g.d.get("key", key) != key:
        sys.exit(f"plan_gate: {g.dir} holds the gate of another plan, rival, table or text. Use a new --out")
    if g.d.get("judge", {}).get("pass") and os.path.isfile(g.d.get("file", "")):
        return say(f"gate 1 and 2 passed before: {g.p('plan.lines')}")
    g.d.pop("stopped", None)
    g.keep(key=key, rehearsal=a.rehearse, need={"lead": a.lead, "off": a.off})

    shared = {f"{j} and {p}": overlap(judge[j], f) for j in judge for p, f in [*planning.items(), *seen.items()]}
    g.keep(overlap=shared)
    if bad := {k: v for k, v in shared.items() if v > 0.05}:
        g.stop("text", [f"{k} share {v:.0%} of their passages" for k, v in bad.items()], "judge on text that nothing was planned, priced or rounded on")

    # 1 prices
    G, tool = Groups(T), Tools(g, a)
    low = {n: lower(T[n], t) for n, t in plan.items()}
    for n, x in (("PLAN", plan), ("LOW", low), ("RIVAL", rival)):
        write_lines(g.p(n + ".lines"), {**x, **rest})
    say("gate 1 of 3, prices: every group one step down, held against the price tables")
    tool.write(a, ["PLAN", "LOW", "RIVAL"])
    scores = {t: {} for t in planning}
    f = lambda n: g.p("files", n + ".gguf")
    for t, r in tool.score("plan", planning, "PLAN", f("PLAN")).items():
        scores[t]["PLAN"] = r
    for t, r in tool.score("plan", planning, "RIVAL", f("RIVAL")).items():
        scores[t]["RIVAL"] = r
    said_, real, wrong = claim(T, plan, rival, scores, a.far)
    leaps = jumps(T)
    g.keep(claim={"tables": said_, "measured": real, "jumps": leaps})
    say(f"the tables put our plan at {said_:.2f} times the rival's drift, the model at {real:.2f}")
    if wrong and not a.rehearse:
        g.stop("prices", [f"the tables say our plan drifts {said_:.2f} times as much as the rival's types, the model says {real:.2f}",
                          *[f"{h}: layers {x} and {y} are priced {k:.0f} times apart" for h, x, y, k in leaps]],
               "these prices rank the layers wrongly. Measure them: part_sweep.py")  # fmt: skip
    for grp in G.worth_measuring(T, plan):
        have = {t: read_kld(g.p("scores", f"plan-{t}", "kld.tsv")) for t in planning}
        if not all(grp in h for h in have.values()):
            tool.mix(f("PLAN"), f(grp), f("LOW"), G.of(grp))
        for t, r in tool.score("plan", planning, grp, f(grp)).items():
            scores[t][grp] = r
        if os.path.exists(f(grp)):
            os.remove(f(grp))
    rows, factors, bad = check_prices(T, plan, low, G, scores, off=a.off)
    table(rows)
    if a.rehearse and not bad:
        bad = [rows[0]["group"]]
        say("rehearsal: the prices are treated as wrong, so that the way with corrected prices is walked too")
    g.keep(prices={"rows": rows, "disagree": bad, "corrected": bool(bad)})
    budget = sum(size(T[n], t) for n, t in plan.items())
    name = "PLAN"
    if bad:
        F = corrected(T, G, factors, set(rival.values()))
        with open(g.p("prices-fixed.tsv"), "w", encoding="utf-8") as o:
            o.writelines(f"{n}\t{t}\t{b}\t{d:.6g}\n" for n, opts in F.items() for t, (b, d) in sorted(opts.items()))
            o.writelines(outside(a.err))
        new = make_plan(F, budget)
        write_lines(g.p("NEW.lines"), {**new, **rest})
        say(f"the tables disagree with the model on {', '.join(bad)}: prices corrected, plan made again")
        tool.write(a, ["PLAN", "LOW", "RIVAL", "NEW"])
        now = tool.score("plan", planning, "NEW", f("NEW"))
        change = sum(now[t][0] / scores[t]["PLAN"][0] for t in planning) / len(planning) - 1
        g.keep(remade={"change": change, "used": change < 0})
        if change < 0:  # corrected prices are still an estimate: the new plan is only used when it measures better
            plan, name = new, "NEW"
        say(f"the new plan drifts {abs(change):.1%} {'less' if change < 0 else 'MORE'} than the first on the planning texts: {'used' if change < 0 else 'the first plan stays'}")
    else:
        F = T
        say("the tables and the model agree: the plan stays")
    write_lines(g.p("plan.lines"), {**plan, **rest})
    g.keep(plan={"key": key_of({**plan, **rest}), "file": g.p("plan.lines"), "bytes": budget, "remade": name == "NEW"})

    # 2 the plan against the rival, at the rival's bytes
    theirs = sum(size(T[n], t) for n, t in rival.items())
    say("gate 2 of 3, plan: ours against the rival's types, both with ordinary rounding, on text nothing was planned on")
    files = ["PLAN", "LOW", "RIVAL"] + (["NEW"] if bad else [])
    judged = name
    if abs(budget / theirs - 1) > 0.01:
        judged = "MATCH"
        write_lines(g.p("MATCH.lines"), {**make_plan(F if name == "NEW" else T, theirs), **rest})
        files.append("MATCH")
        say(f"our planned weights take {budget / 1e9:.2f} GB, the rival's {theirs / 1e9:.2f}: judged on a plan of ours at the rival's bytes")
    tool.write(a, files)
    ours, them = tool.score("judge", judge, judged, f(judged)), tool.score("judge", judge, "RIVAL", f("RIVAL"))
    if name != judged:
        tool.score("judge", judge, name, f(name))
    if a.rival_file:
        g.keep(rival_finished=tool.score("judge", judge, "RIVAL-DONE", a.rival_file))
    good, why = ahead(ours, them, a.lead)
    if a.rehearse and not good:
        good = True
        say("rehearsal: a losing plan goes on, this result says nothing")
    g.keep(judge={"pass": good, "ours": ours, "rival": them, "why": why, "at_rival_bytes": judged == "MATCH"}, judge_text=judge, file=f(name), chunks=a.chunks, ctx=a.ctx)
    for w in why:
        say("  " + w)
    if not good:
        g.stop("plan", why, "change the plan or the prices; the rounding would not make up for a worse layout")
    for n in {"LOW", "MATCH", "RIVAL", "PLAN", "NEW"} - {name}:
        if os.path.exists(f(n)):
            os.remove(f(n))
    say(f"GATE 1 and 2 PASSED. The plan: {g.p('plan.lines')}. Next: plan_gate.py trial (its layers: {' '.join(map(str, trial_layers(plan)))})")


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
    if not g.d.get("judge", {}).get("pass"):
        sys.exit("plan_gate: the plan has not passed `run` yet")
    a.chunks, a.ctx = g.d["chunks"], g.d["ctx"]
    tool, judge, types = Tools(g, a), texts(f"{k}={v}" for k, v in g.d["judge_text"].items()), read_lines(g.p("plan.lines"))
    L = trial_layers(types)
    rx = r"^blk\.(" + "|".join(map(str, L)) + r")\..*weight$"
    g.d.pop("stopped", None)
    say(f"gate 3 of 3, rounding: layers {' '.join(map(str, L))} alone, the rest of the model as it is")
    rounded = g.p("files", "rounded.gguf")
    rep = g.p("round.json")
    if not (os.path.isfile(rounded) and os.path.isfile(rep)):
        do(python("iq_round.py", "--ref", a.ref, "--file", g.d["file"], "--hess", a.hess, "--out", rounded, "--match", rx, "--report", rep, *a.round.split()), g.p("round.log"), tool.env)
    done = [t["name"] for t in json.load(open(rep, encoding="utf-8"))["tensors"]]
    if not {int(NAME.match(n)[1]) for n in done} >= set(L):
        sys.exit(f"plan_gate: the rounding did not touch every one of the layers {L}: see {g.p('round.log')}")
    r = {}
    for n, src in (("TRIAL-ORDINARY", g.d["file"]), ("TRIAL-ROUNDED", rounded)):
        f = g.p("files", n + ".gguf")
        have = {t: read_kld(g.p("scores", f"judge-{t}", "kld.tsv")) for t in judge}
        if not all(n in h for h in have.values()):
            tool.mix(a.ref, f, src, done)
        r[n] = tool.score("judge", judge, n, f)
        if os.path.exists(f):
            os.remove(f)
    good, why = ahead(r["TRIAL-ROUNDED"], r["TRIAL-ORDINARY"], a.gain)
    good = good or bool(g.d.get("rehearsal"))
    kept = {"pass": good, "layers": L, "rounded": r["TRIAL-ROUNDED"], "ordinary": r["TRIAL-ORDINARY"], "why": why}
    if done_ := g.d.get("rival_finished"):  # what the finished file may score, if the whole model gains what the three layers did
        kept["gain"] = good
        kept["forecast"] = {t: [g.d["judge"]["ours"][t][0] * r["TRIAL-ROUNDED"][t][0] / r["TRIAL-ORDINARY"][t][0], done_[t][0]] for t in judge}
        why = why + [f"{t}: our finished file should score about {x:.4f}, the rival's scores {y:.4f}" for t, (x, y) in kept["forecast"].items()]
        kept["pass"] = good = good and all(x < y for x, y in kept["forecast"].values())
    g.keep(trial=kept)
    for w in why:
        say("  " + w)
    if not good and kept.get("gain"):
        g.stop("forecast", why, "the finished file would still lose to the rival's: ask for more bytes, or change the plan")
    if not good:
        g.stop("rounding", why, "change the rounding or the text it learns from, or publish the plan with ordinary rounding")
    say("GATE PASSED: prices, plan and rounding. Right before the full rounding call plan_gate.py require")


def cmd_require(a):
    g = Gate(a.out)
    d, why = g.d, []
    if not d:
        why.append("the gate has not been run")
    else:
        if d.get("rehearsal"):
            why.append("it was only a rehearsal")
        if d.get("stopped"):
            why += [f"it stopped at the {d['stopped']['check']} check", *d["stopped"]["why"]]
        if not d.get("judge", {}).get("pass"):
            why.append("the plan has not beaten the rival's types")
        if not d.get("trial", {}).get("pass"):
            why.append("the rounding has not been shown to help on every text")
        if d.get("plan", {}).get("key") != key_of(read_lines(a.types)):
            why.append(f"{a.types} is not the plan that was checked")
    if not why:
        say("GATE: this plan passed")
    elif a.override and len(a.override.split()) >= 3:
        g.keep(override={"reason": a.override, "types": key_of(read_lines(a.types)), "in_spite_of": why})
        say("=" * 100 + f"\nGATE OVERRIDDEN: {a.override}\nIn spite of:\n  " + "\n  ".join(why) + "\n" + "=" * 100)
    else:
        say("=" * 100 + "\nGATE: STOP. No full run for this plan:\n  " + "\n  ".join(why))
        say(("--override needs a reason of at least three words" if a.override else "To go on anyway: --override 'why'") + "\n" + "=" * 100)
        sys.exit(STOP)


def table(rows):
    ts = list(dict.fromkeys(r["text"] for r in rows))
    say(f"{'group':20}{'tables':>9}" + "".join(f"{t:>12}{'ratio':>7}" for t in ts))
    for g in dict.fromkeys(r["group"] for r in rows):
        R = {r["text"]: r for r in rows if r["group"] == g}
        say(f"{g:20}{next(iter(R.values()))['said']:9.4f}" + "".join(f"{R[t]['measured']:12.4f}{R[t]['ratio']:7.2f}" for t in ts) + ("   disagrees" if any(r["disagrees"] for r in R.values()) else ""))


def cmd_types(a):
    """the types of a finished file, for --rival"""
    import gguf

    write_lines(a.to, {t.name: t.tensor_type.name for t in gguf.GGUFReader(a.file).tensors if sum(int(x) > 1 for x in t.shape) > 1})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    r, t, q, l, y = (s.add_parser(x) for x in ("run", "trial", "require", "layers", "types"))
    for x in (r, t, q):
        x.add_argument("--out", required=True, help="the gate's folder")
    for x in (r, t):
        x.add_argument("--ref", required=True)
        x.add_argument("--llama", required=True, help="folder with llama.cpp's programs")
        x.add_argument("--offload", default="-ngl 999", help="llama-perplexity's options for the card. '' lets llama.cpp fit the model by itself")
    r.add_argument("--imatrix", required=True)
    r.add_argument("--err", nargs="+", required=True)
    r.add_argument("--types", required=True)
    r.add_argument("--rival", required=True, help="the best rival's types (or stock's), as `types` writes them")
    r.add_argument("--rival-file", help="the rival's finished file: then `trial` also says whether ours should end up ahead of it")
    r.add_argument("--plan-text", nargs="+", required=True, metavar="NAME=FILE")
    r.add_argument("--judge-text", nargs="+", required=True, metavar="NAME=FILE")
    r.add_argument("--seen-text", nargs="+", default=[], metavar="NAME=FILE", help="more text the plan or the rounding read: compared with the judge texts, not scored")
    r.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    r.add_argument("--extra", default="", help="more llama-quantize options for quant_many.py, e.g. 'output-tensor-type=q5_K'")
    r.add_argument("--chunks", type=int, default=32)
    r.add_argument("--ctx", type=int, default=2048)
    r.add_argument("--lead", type=float, default=0.02, help="how much less drift than the rival the plan needs on every text (0.02 is 2%%)")
    r.add_argument("--off", type=float, default=1.3, help="how many times too high or low a group's price may be")
    r.add_argument("--far", type=float, default=2.0, help="how many times better the tables may call our plan than the model does")
    r.add_argument("--rehearse", action="store_true", help="for a kit's small first pass: walk the corrected-prices way whatever the scores say. `require` refuses this gate")
    t.add_argument("--hess", required=True, help="the input sums, at least of the layers that `layers` names")
    t.add_argument("--round", default="", help="more iq_round.py options, the same as the full run will use")
    t.add_argument("--gain", type=float, default=0.02, help="how much the rounding must take off on every text")
    for x in (q, l):
        x.add_argument("--types", required=True)
    q.add_argument("--override", default="")
    l.add_argument("--regex", action="store_true")
    y.add_argument("file")
    y.add_argument("to")
    a = ap.parse_args()
    {"run": cmd_run, "trial": cmd_trial, "require": cmd_require, "layers": cmd_layers, "types": cmd_types}[a.cmd](a)


if __name__ == "__main__":
    main()
