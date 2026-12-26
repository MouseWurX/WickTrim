#!/usr/bin/env python3
"""Makes the plans behind our three Dory2.0 4B files again from the 12,632 single tests, and checks them against plans/.

A part's price at a type is its error in a test where only that part was squeezed, averaged over six kinds of text, less what the same part scores at Q8_0 (reading a
changed model costs a little by itself, and how much depends on the part), plus a fifteenth of its Q6_K price for what Q8_0 itself costs. A plan is the cheapest mix that
is no bigger than Xylolabs' file of the same type name. At 2.4 and 3.0 GB any part may take any type. At 2.7 GB the plan starts from the types in Xylolabs' file, and a
part only changes type if that is cheaper by more than the noise in its test. Needs only Python."""
import collections, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TEXTS = ("wiki", "code", "medicine", "science", "math", "tools")
NOT_USED = {"TQ1_0", "TQ2_0", "PTQ1_0", "NVFP4", "F8_E4M3", "F32", "F16", "BF16"}  # tested, but left out of these plans
REST = 7917024  # bytes of the file that no plan changes: the header and the parts too small to squeeze


def read(name):
    with open(os.path.join(HERE, name)) as f:
        head = f.readline().rstrip("\n").split("\t")
        return [dict(zip(head, line.rstrip("\n").split("\t"))) for line in f]


def prices(rows):
    bytes_, seen, noise = collections.defaultdict(dict), {}, {}
    for r in rows:
        bytes_[r["part"]][r["type"]] = int(r["bytes"])
        if r["wiki"]:
            seen[r["part"], r["type"]] = sum(float(r[t]) for t in TEXTS) / 6
            noise[r["part"], r["type"]] = float(r["noise"])
    price = {}
    for (n, t), e in seen.items():
        own = seen[n, "Q8_0"]
        price[n, t] = max(e - own + (max(seen[n, "Q6_K"] - own, 0) / 15 if (n, "Q6_K") in seen else 0), 0)
    return bytes_, price, noise


def cheapest(price, bytes_, budget):
    """Start every part at its smallest useful type, then buy the steps that take off the most error for a byte until the budget is spent."""
    hull = {}
    for n in {k[0]: 0 for k in price}:
        h = []
        for b, e, t in sorted((bytes_[n][t], price[n, t], t) for t in bytes_[n] if t not in NOT_USED):
            if h and e >= h[-1][1]:
                continue
            if h and b == h[-1][0]:
                h.pop()
            while len(h) > 1 and (h[-1][1] - h[-2][1]) * (b - h[-2][0]) >= (e - h[-2][1]) * (h[-1][0] - h[-2][0]):
                h.pop()
            h.append((b, e, t))
        hull[n] = h
    steps = sorted((((h[i][1] - h[i + 1][1]) / (h[i + 1][0] - h[i][0]), n, i) for n, h in hull.items() for i in range(len(h) - 1)), reverse=True)
    at, used, full = dict.fromkeys(hull, 0), sum(h[0][0] for h in hull.values()), set()
    for _, n, i in steps:
        more = hull[n][i + 1][0] - hull[n][i][0]
        if n in full or at[n] != i:
            continue
        if used + more <= budget:
            used, at[n] = used + more, i + 1
        else:
            full.add(n)
    return {n: hull[n][i][2] for n, i in at.items()}


def main():
    bytes_, price, noise = prices(read("single-tests.tsv"))
    theirs = read("xylolabs-types.tsv")
    fixed = REST + sum(next(iter(v.values())) for v in bytes_.values() if len(v) == 1)
    wrong = 0
    for name in ("IQ4_XS", "Q4_K_M", "Q5_K_M"):
        layout = {r["part"]: r[name] for r in theirs}
        budget = sum(bytes_[n][t] for n, t in layout.items())
        p = price if name != "Q4_K_M" else {(n, t): e + (noise[n, t] if t != layout[n] else 0) for (n, t), e in price.items()}
        plan = cheapest(p, bytes_, budget)
        with open(os.path.join(HERE, "plans", name + ".txt")) as f:
            made = dict(line.strip().split("=") for line in f if line.strip())
        off = [n for n in made if plan.get(n) != made[n]] + [n for n in plan if n not in made]
        wrong += len(off)
        size = fixed + sum(bytes_[n][t] for n, t in plan.items())
        print(f"{name}: {size / 1e9:.3f} GB, {len(made) - len(off)} of {len(made)} parts as in the published file" + (f"; differs: {off[:5]}" if off else ""))
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
