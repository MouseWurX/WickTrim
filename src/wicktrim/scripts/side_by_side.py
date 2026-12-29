"""Read one list of tests on several graphics cards, or several computers, at once, and put the scores together again.

    side_by_side.py run  --arms SWEEP/arms.tsv --out SWEEP/sweep.tsv [--cards 8 | --cards 0,1,3] [--share 2/4] -- READER --ref REF.gguf --words wiki=.. ...
    side_by_side.py join --arms SWEEP/arms.tsv --out SWEEP/sweep.tsv  A/sweep.tsv B/sweep.tsv ...
    side_by_side.py round [--cards 8] [--share 2/4] -- python iq_round.py --gate .. --out FILE.gguf ..
    side_by_side.py plan --tests 12632 --seconds 4.8 --price 1.09 --hours 3 [--start 90] [--alone 40]

run: a test does not hang on another one, so the list is split and each card reads its share with a reader of its own (part_sweep or part_read.py; what
stands behind -- is its command, without --arms and --out). --share 2/4 is for several computers: this one is the second of four and reads that part of the
list only. A run that stops goes on where it was. If a card fails, the tests it did not finish go to the cards that are left.

join: puts together what several computers read. Every test of the list has to be there on every text, once.

What is joined must have been read the same way: the same files, by content, the same reader and engine, the same options and the same kind of card. And
every reader also reads the first two tests of the whole list: if those come out different, nothing is joined. There is no option that skips a check.

round: the same for the rounding, where no weight hangs on another one either. Each card rounds its share of them and leaves it in FILE.gguf.shares; then
iq_round.py puts them in the file, after it has checked what each was made from, and rounds itself what is missing. With several computers, bring their
.shares folders together on one of them and run it there without --share.

plan: how long a number of cards takes and what it costs, before anything is rented. --seconds: what a test took on this kind of card. --start: seconds
until a reader begins. --alone: minutes of the steps before and after, which one card does while the others wait and are paid for.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time

from cores import cores

CONTROLS = 2      # tests that every reader reads, to see that they agree
NEAR = 0.02       # how far two readers' scores of the same test may be apart
LIMITS = "/sys/fs/cgroup"
OWN = {"--threads", "--cache", "--hold", "--device"}   # these change how fast it goes, not what is read


def stop(why):
    sys.exit(f"side_by_side: {why}")


def say(x):
    print(x, flush=True)


def arms_of(path):
    """{test: its lines}, in the list's order"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip() and not l.startswith("#"):
                out.setdefault(l.split("\t")[0], []).append(l if l.endswith("\n") else l + "\n")
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def pairs(cmd):
    """the reader's options with their values: [(option, value or None)]"""
    out, i = [], 0
    while i < len(cmd):
        if cmd[i].startswith("--"):
            more = i + 1 < len(cmd) and not cmd[i + 1].startswith("--")
            out.append((cmd[i], cmd[i + 1] if more else None))
            i += more
        i += 1
    return out


def texts_of(cmd):
    return [v.split("=", 1)[0] for k, v in pairs(cmd) if k in ("--words", "--pictures")]


def program(cmd):
    """the reader's own file and the engine's libraries it loads"""
    files = [x for x in cmd[:2] if os.path.isfile(x) and not os.path.basename(x).startswith("python")] or [cmd[0]]
    libs = {}
    where = [v for k, v in pairs(cmd) if k == "--ggml"]
    if where:   # part_read.py
        libs = {x: os.path.join(where[0], x) for x in os.listdir(where[0]) if x.startswith(("libggml", "ggml")) and ".so" in x}
    else:
        try:
            said = subprocess.run(["ldd", files[0]], capture_output=True, text=True).stdout
        except OSError:   # Windows, Mac: the reader's own file has to do
            said = ""
        libs = {m[1]: m[2] for m in re.finditer(r"(lib(?:llama|ggml|mtmd)\S*) => (\S+)", said)}
    return {os.path.basename(p).split("-")[0]: sha(p) for p in files} | {n: sha(p) for n, p in sorted(libs.items())}


def names_of_cards():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        return []
    return [x.strip() for x in r.stdout.splitlines() if x.strip()] if not r.returncode else []


def processor():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            return next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "processor")
    except OSError:
        return "processor"


def made(cmd, card):
    """what the scores hang on. Two shares may only be joined if all of it is the same"""
    options = []
    for k, v in pairs(cmd):
        if k in OWN or k == "--ggml":
            continue
        name, path = v.split("=", 1) if v and k in ("--words", "--pictures") else ("", v or "")
        if os.path.isfile(path):
            v = f"{name}={sha(path)}"
        elif os.path.isdir(path):
            v = " ".join(f"{x}:{os.path.getsize(os.path.join(path, x))}" for x in sorted(os.listdir(path)) if x.endswith((".safetensors", "config.json")))
        options.append([k, v])
    return {"program": program(cmd), "options": sorted(options, key=str), "card": card}


def differs(a, b):
    """what two shares were not read alike in"""
    if a["card"] != b["card"]:
        return f"another kind of card ({a['card']}, {b['card']})"
    if x := sorted(k for k in {*a["program"], *b["program"]} if a["program"].get(k) != b["program"].get(k)):
        return f"another build of {x[0]}"
    if x := [k for k, v in a["options"] if [k, v] not in b["options"]] + [k for k, v in b["options"] if [k, v] not in a["options"]]:
        return f"another {x[0]}"
    return None


def load(path):
    p = path + ".made.json"
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write(path, text):
    with open(path + ".part", "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(path + ".part", path)


def rows_of(path):
    """{(test, text): (its score line, its line of pieces)}, only what is whole in both files"""
    from part_sweep import mend
    keys, got = mend(path), [{}, {}]
    for g, p in zip(got, (path, path + ".pieces")):
        if os.path.isfile(p):
            with open(p, encoding="utf-8", newline="") as f:
                for l in f:
                    g[tuple(l.split("\t")[:2])] = l
    return {k: (got[0][k], got[1][k]) for k in got[0] if k in keys}


def take_in(have, more, arms, who, once):
    """add a share's scores to what there is. The tests that every reader reads must agree; any other one may come only once"""
    known, both = {*arms, "(again)"}, set(list(arms)[:CONTROLS])
    score = lambda x: float(x[0].split("\t")[2])
    agreed = 0
    for k, x in more.items():
        if k[0] not in known:
            stop(f"{who} holds a test that is not in the list: {k[0]}")
        if k not in have:
            have[k] = x
        elif k[0] in both:
            a, b = score(have[k]), score(x)
            noise = score(have[("(again)", k[1])]) if ("(again)", k[1]) in have else 1e-5
            if abs(a - b) > max(NEAR * max(a, b), noise):
                stop(f"{who} does not agree with the others: {k[0]} on {k[1]} is {b:.6f} there and {a:.6f} before. Nothing was joined")
            agreed += 1
        elif once and k[0] != "(again)":
            stop(f"{k[0]} on {k[1]} was read twice, the second time in {who}. Two shares overlap")
    return agreed


def keep(out, rows):
    write(out, "".join(x[0] for x in rows.values()))
    write(out + ".pieces", "".join(x[1] for x in rows.values()))


def die_with_me():
    """a reader must not go on alone, on a card that is paid for, when this program is gone"""
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)


def share_of(names, k, n):
    """the k-th of n shares, from 1. The list is in a mixed order, so every share gets some of each kind"""
    return names[k - 1::n]


def progress(logs):
    """(done, to do, minutes left) over all readers"""
    done = of = left = 0
    for p in logs:
        with open(p, "rb") as f:
            f.seek(max(0, os.path.getsize(p) - 4096))
            m = re.findall(r"(\d+)/(\d+) .*about (\d+) min left", f.read().decode("utf-8", "replace"))
        if m:
            done, of, left = done + int(m[-1][0]), of + int(m[-1][1]), max(left, int(m[-1][2]))
    return done, of, left


def readers(cmd, jobs, side, threads, look=15):
    """one reader a job, at once. jobs: [(name, its cards or None, arms file, out file)] -> {name: exit code}"""
    todo, logs, room = {}, [], hold(cmd, len(jobs))
    try:
        for name, cards, arms, out in jobs:
            env, own = dict(os.environ), list(cmd)
            if cards is not None:
                env["CUDA_VISIBLE_DEVICES"] = cards
            if "--cache" in own:   # squeezed weights are deleted after the last test of a reader that wants them, so it needs its own
                i = own.index("--cache") + 1
                own[i] = os.path.join(own[i], name)
                os.makedirs(own[i], exist_ok=True)
            log = os.path.join(side, name + ".log")
            with open(log, "w", encoding="utf-8") as f:
                todo[name] = subprocess.Popen([*own, *room, "--threads", str(max(1, threads // len(jobs))), "--arms", arms, "--out", out], stdin=subprocess.DEVNULL, stdout=f,
                                              stderr=subprocess.STDOUT, env=env, preexec_fn=die_with_me if os.name == "posix" else None)
            logs.append(log)
        last, t0 = None, 0
        while any(p.poll() is None for p in todo.values()):
            time.sleep(0.2)
            if time.time() - t0 > look and (now := progress(logs))[1] and now != last:
                say(f"part_sweep: {now[0]}/{now[1]} on {len(jobs)} at once, about {now[2]} min left")
                last, t0 = now, time.time()
        return {n: p.returncode for n, p in todo.items()}
    finally:
        for p in todo.values():
            if p.poll() is None:
                p.kill()
                p.wait()


def hold(cmd, n):
    """each part_sweep would take half of the free memory for plans made ahead: here it is a share of it"""
    if n < 2 or "--hold" in cmd or not os.path.basename(cmd[0]).startswith("part_sweep"):
        return []
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            free = int(re.search(r"MemAvailable:\s+(\d+)", f.read())[1]) * 1024
        for f in ("memory.max", "memory/memory.limit_in_bytes"):   # a rented part of a computer, in the newer way and the older
            if os.path.isfile(p := os.path.join(LIMITS, f)):
                with open(p, encoding="utf-8") as g:
                    free = min(free, int(x)) if (x := g.read().strip()) != "max" else free
    except (OSError, TypeError):
        free = 0
    return ["--hold", f"{free / 2 / n / 1e9:.2f}"]


def chosen(which, there):
    """'4' is four cards, '0,2,3' these three, '0,1;2,3' two readers with two cards each. None: all there are"""
    if which is None or which.isdigit():
        return [str(i) for i in range(there if which is None else int(which))]
    return [x for x in which.split(";" if ";" in which else ",") if x]


def cmd_run(a, cmd):
    if not cmd or {"--arms", "--out"} & {k for k, _ in pairs(cmd)}:
        stop("the reader's own command goes behind --, without --arms and --out")
    cmd = [x for i, x in enumerate(cmd) if x != "--threads" and (not i or cmd[i - 1] != "--threads")]
    all_arms, texts, side = arms_of(a.arms), texts_of(cmd), a.out + ".side"
    if not all_arms or not texts:
        stop("no tests, or no texts")
    k, n = (int(x) for x in a.share.split("/"))
    if not 1 <= k <= n:
        stop("--share wants K/N, the first is 1/N")
    names, first = share_of(list(all_arms), k, n), list(all_arms)[:CONTROLS]
    if n > 1:
        names = [*first, *(x for x in names if x not in first)]
    there = names_of_cards()
    cards = [None] * a.readers or chosen(a.cards, len(there))
    if not cards:
        stop("no graphics card found. --readers N reads with N programs on the processor")
    kinds = {there[int(i)] if i.isdigit() and int(i) < len(there) else "?" for c in cards if c is not None for i in c.split(",")} or {processor()}
    if len(kinds) > 1:
        stop(f"these cards are not all of one kind: {', '.join(sorted(kinds))}. Their scores can't be compared")
    now = made(cmd, kinds.pop())
    # finished files that a test takes weights from: they may stand elsewhere on another computer, but must be the same
    for f in sorted({l.rstrip("\r\n").split("\t")[2] for L in all_arms.values() for l in L} - {""}):
        if not f.startswith("@"):
            now["options"].append(["finished file", sha(f)])
    os.makedirs(side, exist_ok=True)
    have = rows_of(a.out) if os.path.isfile(a.out) else {}
    was = load(a.out)
    if have and was and (x := differs(was, now)):
        stop(f"{a.out} was read with {x}. Go on with the same, or start a new one")

    def absorb(strict):
        for f in sorted(os.listdir(side)):
            p = os.path.join(side, f)
            if not f.endswith(".tsv") or f.endswith(".arms.tsv"):
                continue
            if load(p) == now:
                take_in(have, rows_of(p), all_arms, f"{f} of {side}", False)
            elif strict:
                stop(f"{p} was not read the way it should")
            for x in (p, p + ".pieces", p + ".made.json", p + ".missing", p + ".together"):   # its scores are in the list now, or were made in another way
                if os.path.isfile(x):
                    done.append(x)
        keep(a.out, have)
        write(a.out + ".made.json", json.dumps(now))
        while done:
            os.remove(done.pop())
    done = []
    absorb(False)   # what a run that was stopped left behind
    turn = 0
    while left := [x for x in names if any((x, t) not in have for t in texts)]:
        turn += 1
        use = cards[:max(1, len(left) // 4)]   # a reader takes a while to begin: not for a handful of tests
        jobs = []
        for i, c in enumerate(use):
            mine = share_of(left, i + 1, len(use))
            if len(use) > 1:
                mine = [*(x for x in first if x not in mine), *mine]
            arms, out = os.path.join(side, f"{turn}-{i}.arms.tsv"), os.path.join(side, f"{turn}-{i}.tsv")
            write(arms, "".join(l for x in mine for l in all_arms[x]))
            write(out + ".made.json", json.dumps(now))
            jobs.append((f"{turn}-{i}", c, arms, out))
        say(f"side_by_side: {len(left)} tests, {len(use)} readers at once")
        ends = readers(cmd, jobs, side, a.threads)
        with open(os.path.join(side, jobs[0][0] + ".log"), encoding="utf-8", errors="replace") as f:
            for l in f:
                if "own perplexity" in l or "expert picks" in l or "(again)" in l:
                    say(l.rstrip())
        if 4 in ends.values():   # part_read.py: it can't read this model
            with open(os.path.join(side, next(x for x, r in ends.items() if r == 4) + ".log"), encoding="utf-8", errors="replace") as f:
                say(f.read().strip().split("\n")[-1])
            sys.exit(4)
        before = len(have)
        absorb(True)
        bad = [x for x, r in ends.items() if r]
        for x in bad:
            with open(os.path.join(side, x + ".log"), encoding="utf-8", errors="replace") as f:
                say(f"side_by_side: reader {x} stopped (exit {ends[x]}):\n    " + "\n    ".join(f.read().strip().split("\n")[-4:]))
        cards = [c for c, (x, *_) in zip(use, jobs) if x not in bad] + cards[len(use):]
        if not cards or len(have) == before:
            if all(ends[x] == -9 for x in bad):   # the system stopped them, mostly for want of memory
                sys.exit(9)
            stop(f"no reader is left, with {len([x for x in names if any((x, t) not in have for t in texts)])} tests to go. The same command goes on from here")
    whole(a.out, have, names, texts)


def rounder(card, n):
    """the settings of one of n rounders. They share the processor's cores, also when each has its own card: with a thread for every core in each of them they mostly wait for each other"""
    env = {**os.environ, "OMP_NUM_THREADS": str(max(1, cores() // n))}
    return env if card is None else {**env, "CUDA_VISIBLE_DEVICES": card}


def cmd_round(a, cmd):
    if not cmd or "--share" in cmd:
        stop("iq_round.py's own command goes behind --, without --share")
    k, n = (int(x) for x in a.share.split("/"))
    cards = [None] * a.readers or chosen(a.cards, len(names_of_cards()))
    if not 1 <= k <= n or not cards:
        stop("--share wants K/N, the first is 1/N" if cards else "no graphics card found. --readers N uses N programs on the processor")
    rc = [0]
    if len(cards) > 1 or n > 1:
        todo = []
        for i, c in enumerate(cards, 1):
            todo.append(subprocess.Popen([*cmd, "--share", f"{(k - 1) * len(cards) + i}/{n * len(cards)}"], stdin=subprocess.DEVNULL, env=rounder(c, len(cards)), preexec_fn=die_with_me if os.name == "posix" else None))
        rc = [p.wait() for p in todo]
        if any(rc):
            say(f"side_by_side: {sum(map(bool, rc))} of {len(rc)} stopped before the end" + (". What they left is rounded now" if n == 1 else ". The same command goes on from here"))
    if n > 1:
        sys.exit(1 if any(rc) else 0)
    sys.exit(subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode)


def whole(out, have, names, texts):
    if gone := [(x, t) for x in names for t in texts if (x, t) not in have]:
        stop(f"{len(gone)} readings are missing, for example {gone[0][0]} on {gone[0][1]}")
    say(f"side_by_side: {len(names)} tests on {', '.join(texts)}, each there once: {out}")


def cmd_join(a):
    arms, have, first, texts = arms_of(a.arms), {}, None, None
    if len(set(map(os.path.abspath, a.shares))) != len(a.shares):
        stop("a share is named twice")
    for p in a.shares:
        if not (m := load(p)):
            stop(f"{p} has no .made.json beside it, so nobody can say how it was read")
        if first and (x := differs(first, m)):
            stop(f"{p} was read with {x}. Nothing was joined")
        first = first or m
        rows = rows_of(p)
        if not all((c, t) in rows for c in list(arms)[:CONTROLS] for t in texts_of([x for o in m["options"] for x in (o[0], o[1] or "") if o[0].startswith("--")])):
            stop(f"{p} lacks the first {CONTROLS} tests, which every share has to read")
        take_in(have, rows, arms, p, True)
    texts = texts_of([x for o in first["options"] for x in (o[0], o[1] or "") if o[0].startswith("--")])
    whole(a.out, have, list(arms), texts)
    keep(a.out, have)
    write(a.out + ".made.json", json.dumps(first))


def costs(tests, seconds, price, start, alone, most=16):
    """[(cards, hours, dollars)]: every card reads its share and the tests that all of them read"""
    out = []
    for n in range(1, most + 1):
        own = math.ceil(tests / n) + (CONTROLS if n > 1 else 0)
        h = (own * seconds + start) / 3600 + alone / 60
        out.append((n, h, n * h * price))
    return out


def cmd_plan(a):
    T = costs(a.tests, a.seconds, a.price, a.start, a.alone, a.most)
    pick = next((x for x in T if x[1] <= a.hours), None) if a.hours else None
    for n, h, d in T:
        if n in (1, 2, 4, 8, 16, a.most) or pick and n == pick[0]:
            say(f"{n:3} card{'s' if n > 1 else ' '}  {h:6.1f} h  ${d:7.2f}" + ("   <- the fewest that make it" if pick and n == pick[0] else ""))
    if a.hours and not pick:
        say(f"{a.most} cards don't make it in {a.hours:g} h: the shortest is {T[-1][1]:.1f} h")
    say("Worked out from the seconds a test took, not measured on that many cards.")


def main():
    argv, cmd = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    P = {n: sub.add_parser(n) for n in ("run", "join", "round", "plan")}
    for n in ("run", "join"):
        P[n].add_argument("--arms", required=True)
        P[n].add_argument("--out", required=True)
    for n in ("run", "round"):
        P[n].add_argument("--cards", help="how many, or which: 0,1,3. Two cards for one reader: 0,1;2,3. All that are there if not given")
        P[n].add_argument("--readers", type=int, default=0, help="this many programs on the processor, without a card")
        P[n].add_argument("--share", default="1/1", help="K/N: this computer is the K-th of N")
    P["run"].add_argument("--threads", type=int, default=cores(), help="for all readers together")
    P["join"].add_argument("shares", nargs="+")
    for x, need in (("tests", True), ("seconds", True), ("price", True), ("hours", False), ("start", False), ("alone", False)):
        P["plan"].add_argument("--" + x, type=int if x == "tests" else float, required=need, default=None if need else 0)
    P["plan"].add_argument("--most", type=int, default=16)
    a = ap.parse_args(argv)
    {"run": lambda: cmd_run(a, cmd), "join": lambda: cmd_join(a), "round": lambda: cmd_round(a, cmd), "plan": lambda: cmd_plan(a)}[a.what]()


if __name__ == "__main__":
    main()
