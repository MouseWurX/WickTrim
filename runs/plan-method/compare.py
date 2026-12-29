"""The tables of studies 50 to 52 and 56 to 58, from the raw scores beside this file: python runs/plan-method/compare.py

Each score is the KL divergence of one file from the full model on one piece of text. Pieces are averaged as a geometric mean inside a kind of
text, then over the kinds, so a hard piece doesn't decide alone. The range is the middle 95% of 1,000 redraws of the pieces. Study 57 was written with
plain means inside a kind and 4,000 redraws, so its table is made that way. Study 58 compares the plain means over all kinds."""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVERY = "every part at every type"


def read(name):
    """({(size, plan): log of each piece's score}, {kind of text: which pieces})"""
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        head, *rows = [line.rstrip("\n").split("\t") for line in f]
    kinds = np.array(head[2:])
    return {(r[0], r[1]): np.log(np.array(r[2:], float)) for r in rows}, {k: np.flatnonzero(kinds == k) for k in dict.fromkeys(head[2:])}


def mean(v, kinds):
    return np.mean([v[i].mean() for i in kinds.values()])


def drift(name, size, plan):
    z, kinds = read(name)
    return float(np.exp(mean(z[size, plan], kinds)))


def against(name, plan, base, sizes):
    """(how much more `plan` drifts than `base`, the low end, the high end), as fractions, averaged over the sizes"""
    z, kinds = read(name)
    d = np.mean([z[s, plan] - z[s, base] for s in sizes], 0)
    r = np.random.default_rng(0)
    again = [mean(d, {k: r.choice(i, len(i)) for k, i in kinds.items()}) for _ in range(1000)]
    return tuple(float(np.expm1(x)) for x in (mean(d, kinds), *np.percentile(again, [2.5, 97.5])))


def from_squeezed(name, size, plan):
    """study 57: the plan's change in drift against the one made from full size, as fractions"""
    z, kinds = read(name)
    a, b, r = np.exp(z[size, plan]), np.exp(z[size, "full size"]), np.random.default_rng(0)
    change = lambda pick: np.mean([a[p].mean() / b[p].mean() for p in pick]) - 1
    again = [change([r.choice(i, len(i)) for i in kinds.values()]) for _ in range(4000)]
    return change(list(kinds.values())), *np.percentile(again, [2.5, 97.5])


def main():
    for name in ("qwen3-0.6b.tsv", "granite-1b.tsv"):
        z, _ = read(name)
        sizes = [s for s in dict.fromkeys(s for s, _ in z) if s != "other"]
        print(f"\n{name}\n{'':55}" + "".join(f"{s:>12}" for s in sizes) + f"   against {EVERY}, all sizes")
        for plan in dict.fromkeys(p for s, p in z if s != "other"):
            have = [s for s in sizes if (s, plan) in z]
            line = "".join(f"{drift(name, s, plan):12.4f}" if s in have else " " * 12 for s in sizes)
            if have == sizes and plan != EVERY:
                line += "   {:+.1%} ({:+.1%} to {:+.1%})".format(*against(name, plan, EVERY, sizes))
            print(f"{plan:55}{line}")
        for plan in [p for s, p in z if s == "other"]:
            print(f"{plan:55}{drift(name, 'other', plan):12.4f}")
    print("\nGranite 1B, against the plain file with every expert matrix at one type")
    for plan in (EVERY, "one test a part", "every part, averaged with tests on a squeezed model"):
        for sizes in (["2.0625"], ["3.0625"], ["2.0625", "3.0625"]):
            print(f"{plan:55}{' and '.join(sizes):>18}" + "   {:+.1%} ({:+.1%} to {:+.1%})".format(*against("granite-1b.tsv", plan, "plain file, one type", sizes)))
    print("\nGranite 1B, averaged with tests on a squeezed model, against every part at every type")
    for sizes in (["2.0625", "2.5"], ["3.0625", "3.6"]):
        print(f"{' and '.join(sizes):>18}" + "   {:+.1%} ({:+.1%} to {:+.1%})".format(*against("granite-1b.tsv", "every part, averaged with tests on a squeezed model", EVERY, sizes)))

    print("\nThe second round of tests (study 56), against every part tested alone")
    for name in ("second-round-qwen3-0.6b.tsv", "second-round-granite-1b.tsv"):
        for size, plan in read(name)[0]:
            if plan != "every part tested alone":
                print(f"{name[13:-4]:11} {size}  {plan:45}" + "{:+.1%} ({:+.1%} to {:+.1%})".format(*against(name, plan, "every part tested alone", [size])))

    print("\nThe program's plans under 3 bits, where the parts don't add up (study 56)")
    name, first, last = "small-files-qwen3-0.6b.tsv", "the program's plan", "the program's plan after the second round"
    old = "the same, with the noise rule of 27 December"
    for size, base in read(name)[0]:
        for plan in {last: (), first: (last, old), old: (last,)}.get(base, (last, first)):
            print(f"{size}  {plan:45}against {base:46}" + "{:+.1%} ({:+.1%} to {:+.1%})".format(*against(name, plan, base, [size])))

    print("\nPlans from a start that is squeezed already (study 57), against the plan from full size")
    for name in ("squeezed-start-qwen3-0.6b.tsv", "squeezed-start-granite-1b.tsv"):
        for size, plan in read(name)[0]:
            if size != "other" and plan != "full size":
                print(f"{name[15:-4]:11} {size:9} {plan:95}" + "{:+.1%} ({:+.1%} to {:+.1%})".format(*from_squeezed(name, size, plan)))

    print("\nDory2.0 planned at home (study 58), against the plan from the paid test")
    z, kinds = read("squeezed-start-dory2.tsv")
    for size, plan in z:
        a, b, r = np.exp(z[size, plan]), np.exp(z[size, "paid test: every part at every size"]), np.random.default_rng(0)
        change = lambda pick: np.mean([a[p].mean() for p in pick]) / np.mean([b[p].mean() for p in pick]) - 1
        again = np.percentile([change([r.choice(i, len(i)) for i in kinds.values()]) for _ in range(4000)], [2.5, 97.5])
        print(f"{size}  {plan:45}{np.mean([a[i].mean() for i in kinds.values()]):8.4f}" + ("   {:+.1%} ({:+.1%} to {:+.1%})".format(change(list(kinds.values())), *again) if plan != "paid test: every part at every size" else ""))


if __name__ == "__main__":
    main()
