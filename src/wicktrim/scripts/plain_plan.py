#!/usr/bin/env python3
"""Make the plan: one llama.cpp type per weight, the lowest summed price at an exact number of bytes.

  plain_plan.py --err prices.tsv [--err more.tsv] --budget-bytes B --out types.txt [--report plan.json] [--floor 'RE=TYPE']

prices.tsv holds plain_drift.py's rows (name, type, bytes, drift). bits_pick.pick() spends the budget. types.txt is what
llama-quantize reads with --tensor-type-file, one '^name$=type' a line, so llama-quantize writes the file itself and it runs
in any llama.cpp that knows the types. --floor keeps matching weights at no less than a type's bytes.
"""

import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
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


def plan(err, budget, floors=()):
    parts = []
    for n, opts in sorted(err.items()):
        lad = [{"type": t, "bytes": b, "err": d} for t, (b, d) in opts.items()]
        for rx, ft in floors:
            if re.search(rx, n) and ft in opts:
                lad = [o for o in lad if o["bytes"] >= opts[ft][0]] or lad
        parts.append({"name": n, "ladder": clean_ladder(lad), "fixed": None})
    used = pick(parts, budget)
    return parts, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--err", action="append", required=True)
    ap.add_argument("--budget-bytes", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument(
        "--floor", action="append", default=[], help="'REGEX=TYPE': matching tensors take at least that type's bytes"
    )
    a = ap.parse_args()
    err = read_err(a.err)
    if not err:
        raise SystemExit("plain_plan: no rows")
    types = sorted({t for o in err.values() for t in o})
    short = [n for n, o in err.items() if len(o) < len(types)]
    if short:
        print(
            f"plain_plan: {len(short)} tensor(s) lack some types (llama-quantize's fallbacks merge types), e.g. {short[:2]}",
            file=sys.stderr,
        )
    floors = [tuple(f.rsplit("=", 1)) for f in a.floor]
    parts, used = plan(err, a.budget_bytes, floors)
    if used > a.budget_bytes:
        raise SystemExit(f"plain_plan: even the smallest types take {used} bytes, over the budget {a.budget_bytes}")
    with open(a.out, "w") as f:
        for p in parts:
            o = p["ladder"][p["pick"]]
            f.write("^" + re.escape(p["name"]).replace("\\_", "_") + "$=" + o["type"].lower() + "\n")
    count = {}
    for p in parts:
        t = p["ladder"][p["pick"]]["type"]
        count[t] = count.get(t, 0) + 1
    drift = sum(p["ladder"][p["pick"]]["err"] for p in parts)
    print(
        f"plan: {len(parts)} tensors, {used} of {a.budget_bytes} bytes ({used / a.budget_bytes:.2%}), drift {drift:.4g}; types "
        + ", ".join(f"{t} {n}" for t, n in sorted(count.items(), key=lambda x: -x[1]))
    )
    if a.report:
        json.dump(
            {
                "budget": a.budget_bytes,
                "used": used,
                "drift": drift,
                "types": count,
                "tensors": {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts},
            },
            open(a.report, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
