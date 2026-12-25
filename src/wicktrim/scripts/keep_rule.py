#!/usr/bin/env python3
"""The one rule for "is this file good enough to keep": it wins clearly overall and is not worse on any text (the owner, 25 December 2026).

    keep_rule.py OURS.tsv OTHER.tsv        two files' scores, a line a text: text <tab> drift <tab> its standard error

Every place that lets a plan win or lose asks `judged` here, so that no two places can differ. It holds one file against ONE other file of the same size.

  r         on each text, our mean KL divergence over the other file's. Under 1 is closer to the full model
  overall   the geometric mean of r over the texts. Every text counts the same, however hard it is and however much of it was read. (The mean of the logs:
            10% better on one text and 10% worse on another cancel out.) Pictures are one more text for a model that can see, your own prompts are another
  noise     the standard error of ln r. If both files were scored on the same pieces and each piece's score was kept, from the differences piece by piece
            (`paired`). If only a mean and an error are left, from both errors together, which overstates it. With only a few pieces the paired number
            comes out somewhat small: 15% for 40 very uneven ones

  1. it wins clearly overall: at least WIN less drift, and by more than twice the noise of the overall ratio
  2. it is not worse on any text: r may be over 1 by no more than twice that text's noise, AND by no more than SLACK. The second limit is there because
     little text means much noise, and a real loss must not pass for that reason

  A text on which it is behind by more than SLACK but within the noise is `unsure`: not a pass, and not a proven loss either. More text can settle it."""
import math
import sys

WIN = 0.02    # overall
SLACK = 0.02  # on one text
TIMES = 2     # the noise


def paired(ours, theirs, words=None):
    """noise of ln(ours / theirs) from the two files' scores on the same pieces, in the same order. words: how many each piece counts for"""
    n = len(ours)
    if n != len(theirs) or n < 2:
        raise ValueError("paired noise wants two or more pieces, the same ones for both files")
    w = list(words) if words else [1.0] * n
    a, b = sum(x * y for x, y in zip(w, ours)), sum(x * y for x, y in zip(w, theirs))
    r = a / b
    off = [x * (p - r * q) for x, p, q in zip(w, ours, theirs)]   # what each piece adds to the ratio's error
    return math.sqrt(sum(x * x for x in off) * n / (n - 1)) / a


def judged(ours, theirs, noise=None):
    """ours, theirs: {text: (drift, standard error)}, on the same texts. noise: {text: `paired`'s answer}, for the texts that have one.
    -> {"keep", "overall": ratio, "noise": of ln(overall), "clear": check 1, "texts": {text: {"ratio", "noise", "state": ahead | level | unsure | lost}}}"""
    if not ours or set(ours) != set(theirs):
        raise ValueError(f"not the same texts: {sorted(set(ours) ^ set(theirs))}")
    T, logs, var = {}, [], 0.0
    for t in ours:
        (a, ea), (b, eb) = ours[t], theirs[t]
        if not all(math.isfinite(x) for x in (a, ea, b, eb)) or b <= 0 or a < 0 or ea < 0 or eb < 0:
            T[t] = {"ratio": math.inf, "noise": 0.0, "state": "lost"}   # no usable score is never a win
            continue
        a = max(a, 1e-9)
        l, s = math.log(a / b), noise[t] if noise and t in noise else math.hypot(ea / a, eb / b)
        if not math.isfinite(s) or s < 0:
            raise ValueError(f"{t}: the noise is {s}")
        T[t] = {"ratio": a / b, "noise": s, "state": "lost" if l > TIMES * s else "unsure" if l > math.log1p(SLACK) else "level" if l > -TIMES * s else "ahead"}
        logs.append(l)
        var += s * s
    if len(logs) < len(ours):
        return {"keep": False, "overall": math.inf, "noise": 0.0, "clear": False, "texts": T}
    m, s = sum(logs) / len(logs), math.sqrt(var) / len(logs)
    clear = math.exp(m) <= 1 - WIN and m < -TIMES * s
    return {"keep": clear and all(x["state"] in ("ahead", "level") for x in T.values()), "overall": math.exp(m), "noise": s, "clear": clear, "texts": T}


def said(j):
    """the answer for all texts together, in one line"""
    x = 1 - j["overall"]
    if not math.isfinite(x):
        return "overall: no score"
    return f"overall: {abs(x):.1%} {'less' if x >= 0 else 'MORE'} drift, every text counting the same" + ("" if j["clear"] else f" (needs {WIN:.0%} less, and more than twice the noise of {j['noise']:.1%})")


def main():
    S = []
    for p in sys.argv[1:3]:
        with open(p, encoding="utf-8") as f:
            S.append({t: (float(k), float(e)) for t, k, e in (l.rstrip("\n").split("\t")[:3] for l in f if l.strip())})
    j = judged(*S)
    for t, x in j["texts"].items():
        print(f"{t}: ratio {x['ratio']:.4f}, noise {x['noise']:.1%}, {x['state']}")
    print(said(j))
    print("KEEP" if j["keep"] else "NOT KEPT")
    sys.exit(0 if j["keep"] else 3)


if __name__ == "__main__":
    main()
