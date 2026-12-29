#!/usr/bin/env python3
"""Make the plan: one llama.cpp type per weight, the lowest summed price at an exact number of bytes.

  plain_plan.py --ref REF.gguf --imatrix IM.gguf --sweep SWEEP --prices prices.tsv --budget-bytes B --out types.txt [--report plan.json]
                [--rivals rivals-scores.tsv] [--from plan.lines --named plan-1]

prices.tsv is part_sweep.py's table. Before anything is planned, part_sweep.py counts again, from the model's own file and the raw scores, that
every part was tested alone at every size, that the table is what those tests measured, and that it was held against real plans. If not, it exits 3
and there is no plan. bits_pick.pick() spends the budget, and the finished plan is checked against the model's list once more. types.txt is what
llama-quantize reads with --tensor-type-file, one '^name$=type' a line, so llama-quantize writes the file itself and it runs in any llama.cpp that
knows the types.

A plan has to beat every rival's file on every text, and the lowest sum can lose one text while it is far ahead on the others. The rivals' layouts were read as
whole models on the words the parts were tested on (part_sweep.py rivals). If the plan is not foretold to lead the closest one by LEAD everywhere, the texts on
which it leads least get more weight, until it does or gets no better.

--from: a plan made this way before, from inside which parts were tested again (part_sweep.py near). The prices are then those of both rounds together."""

import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import part_sweep  # noqa: E402
from bits_pick import clean_ladder, pick  # noqa: E402


def read_err(paths):
    out = {}
    for p in paths:
        for line in open(p):
            if not line.strip() or line.startswith("#"):
                continue
            n, t, b, d = line.rstrip("\r\n").split("\t")[:4]
            d = float(d)
            if d != d:
                raise SystemExit(f"plain_plan: {n} at {t} has no drift (nan)")
            out.setdefault(n, {})[t] = (int(b), d)
    return out


def plan(err, budget):
    parts = []
    for n, opts in sorted(err.items()):
        lad = [{"type": t, "bytes": b, "err": d} for t, (b, d) in opts.items()]
        parts.append({"name": n, "ladder": clean_ladder(lad), "fixed": None})
    used = pick(parts, budget)
    return parts, used


LEAD = 0.10  # whole plans came out up to 8% from their forecast on a single text
TRIES = 40


def closest(path, texts):
    """{text: drift of the rival that is closest there}, as whole models"""
    S = part_sweep.read_scores(path)
    noise = S.pop("(again)", {})
    if lost := [f"{n} on {t}" for n in S for t in texts if t not in S[n]]:
        raise SystemExit(f"plain_plan: no score for {lost[0]} in {path}")
    return {t: min(part_sweep.above(s, noise)[t] for s in S.values()) for t in texts} if S else {}


def ahead_everywhere(err, budget, B, W, bar, f=1.0, once=0.0):
    """plan(), with the texts weighed so that the plan's smallest lead over `bar` ({text: the closest rival's drift}) is LEAD, or as big as it gets.
    B: {text: {tensor: {TYPE: price}}}, W: {text: weight that makes them count the same}. A whole model drifts f times the sum of its parts and `once` more. -> (parts, used, {text: share of the bar})"""
    m, best = dict.fromkeys(B, 1.0), None
    for k in range(TRIES):
        now = {n: {t: (b, sum(m[x] * W[x] * B[x][n][t] for x in B) / len(B) if n in B[next(iter(B))] else d) for t, (b, d) in o.items()} for n, o in err.items()}
        parts, used = plan(now, budget)
        L = {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts}
        share = {x: (f * sum(P[n][L[n]] for n in P) + once) / bar[x] for x, P in B.items()}
        if best is None or max(share.values()) < max(best[2].values()):
            best = parts, used, share
        if max(best[2].values()) <= 1 - LEAD or used > budget:
            break
        mean = sum(share.values()) / len(share)
        m = {x: m[x] * (share[x] / mean) ** 0.5 for x in m}
    return best


def halves_apart(a, budget):
    """two plans, one from the odd pieces of the texts and one from the even: how much worse is each on the other's pieces than that one's own plan?
    0.05 = 5%. None when the pieces were not kept"""
    T, tests, full, _ = part_sweep.layout_of(a)
    S = part_sweep.halved(a, tests)
    if not S:
        return None
    fixed = sum(part_sweep.nbytes(T[n][0], T[n][1], T[n][3]) for n in full if part_sweep.quant(T[n][3]))
    P = [part_sweep.prices(tests, s) for s in S]
    pick_of = lambda p: {x["name"]: x["ladder"][x["pick"]]["type"] for x in plan({n: {t: (part_sweep.nbytes(T[n][0], T[n][1], t), v) for t, v in o.items()} for n, o in p.items()}, budget - fixed)[0]}
    L = [pick_of(p) for p in P]
    return max(part_sweep.foretold(P[i], L[1 - i]) / part_sweep.foretold(P[i], L[i]) - 1 for i in (0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("ref", "imatrix", "sweep", "prices", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--budget-bytes", type=int, required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--rivals", help="what the files that the plan has to beat drift as whole models (part_sweep.py rivals)")
    ap.add_argument("--from", dest="before", help="the plan that the second round of tests worked in (part_sweep.py near)")
    ap.add_argument("--named", default="plan-1", help="its name in plans-scores.tsv")
    a = ap.parse_args(argv)
    a.dir, a.lines = a.sweep, a.out + ".part"
    _, P, _, d = part_sweep.checked(a)
    err, share, B = read_err([a.prices]), None, part_sweep.by_text(a, P)
    if a.before:
        P, B = part_sweep.second_round(a, P, B, a.before, a.named)
        err = {n: {t: (b, P[n][t] if n in P else v) for t, (b, v) in o.items()} for n, o in err.items()}
    bar = closest(a.rivals, a.weights) if a.rivals else {}
    if bar and min(bar.values()) > 0:
        parts, used, share = ahead_everywhere(err, a.budget_bytes, B, a.weights, bar, d["factors"][d["prices"].index(part_sweep.sha(a.prices))], d["once"])
        print("plan: foretold drift against the closest rival's: " + ", ".join(f"{t} {v:.2f} times" for t, v in share.items()))
    else:
        parts, used = plan(err, a.budget_bytes)
    if used > a.budget_bytes:
        raise SystemExit(f"plain_plan: even the smallest types take {used} bytes, over the budget {a.budget_bytes}")
    with open(a.lines, "w") as f:
        for p in parts:
            o = p["ladder"][p["pick"]]
            f.write("^" + re.escape(p["name"]).replace("\\_", "_") + "$=" + o["type"].lower() + "\n")
    part_sweep.cover(a)   # it says so and stops, and then there is no types.txt
    os.replace(a.lines, a.out)
    count = {}
    for p in parts:
        t = p["ladder"][p["pick"]]["type"]
        count[t] = count.get(t, 0) + 1
    drift = sum(err[p["name"]][p["ladder"][p["pick"]]["type"]][1] for p in parts)
    print(
        f"plan: {len(parts)} tensors, {used} of {a.budget_bytes} bytes ({used / a.budget_bytes:.2%}), drift {drift:.4g}; types "
        + ", ".join(f"{t} {n}" for t, n in sorted(count.items(), key=lambda x: -x[1]))
    )
    apart = halves_apart(a, a.budget_bytes)
    if apart is not None:
        print(f"plan: planned from half of the test text, it would be {apart:.1%} worse on the other half than a plan made for that")
    if a.report:
        json.dump(
            {
                "apart": apart,
                "budget": a.budget_bytes,
                "used": used,
                "drift": drift,
                "share": share,
                "types": count,
                "tensors": {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts},
            },
            open(a.report, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
