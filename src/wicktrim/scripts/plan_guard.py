#!/usr/bin/env python3
"""Which weights did nobody plan?

    plan_guard.py FILE.gguf TYPES.txt [--ok 'RE=why' ...] [--keep8]

llama-quantize squeezes a weight that is missing from the plan to the file's main type. In our first Qwen 4 files that hit
the small joining matrices, and at 3 bits it cost a third of the file's drift. TYPES.txt is plain_plan.py's output (or
"name<tab>type" lines). This lists every weight of the finished file that is not in the plan and is stored under 8 bits,
largest first, and exits 1 if one of them is not named by --ok. Weights at 8 bits or more, and vectors, are only counted.

--keep8, before a planned file is written: FILE is the stock file of that size, and each weight nobody planned is added to
TYPES.txt at 8 bits. That may add at most 0.4% to the file. Past that nothing is added, the list is printed and the exit is 1.
"""

import argparse, collections, os, re, sys

FULL = {"F64", "F32", "F16", "BF16", "Q8_0", "Q8_1", "Q8_K"}


def planned(path):
    out = set()
    for l in open(path, encoding="utf-8"):
        l = l.strip()
        if not l or l.startswith("#"):
            continue
        m = re.fullmatch(r"\^(.+)\$=(\w+)", l)
        out.add(m[1].replace("\\", "") if m else l.split("\t")[0])
    return out


def left_out(path, plan):
    """-> (weights under 8 bits that are not in the plan [(name, type, bytes, words)], how many unplanned ones are at 8 bits or more)"""
    import gguf

    low, high = [], 0
    for t in gguf.GGUFReader(path).tensors:
        if t.name in plan or sum(int(x) > 1 for x in t.shape) < 2:
            continue
        if t.tensor_type.name in FULL:
            high += 1
        else:
            low.append((t.name, t.tensor_type.name, int(t.n_bytes), int(t.n_elements)))
    return sorted(low, key=lambda r: -r[2]), high


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("types")
    ap.add_argument("--ok", action="append", default=[], help="'REGEX=why': known and meant")
    ap.add_argument("--keep8", action="store_true", help="add the unplanned weights to TYPES at 8 bits")
    a = ap.parse_args()
    plan = planned(a.types)
    low, high = left_out(a.file, plan)
    if not plan:
        sys.exit(f"plan_guard: no tensor names in {a.types}")
    ok = [o.rsplit("=", 1) for o in a.ok]
    if bad := [o for o in a.ok if "=" not in o]:
        sys.exit(f"plan_guard: --ok wants 'REGEX=why', not {bad[0]!r}")
    if a.keep8:
        new = [r for r in low if not any(re.search(rx, r[0]) for rx, _ in ok)]
        more = sum(n * 8.5 / 8 - b for _, _, b, n in new)
        size = os.path.getsize(a.file)
        if new and more <= 0.004 * size:
            with open(a.types, "a") as f:
                f.writelines("^" + re.escape(n).replace("\\_", "_") + "$=q8_0\n" for n, *_ in new)
            print(
                f"plan_guard: {len(new)} weights nobody planned stay at 8 bits, {more / 1e6:.1f} MB more: {', '.join(r[0] for r in new[:4])}"
            )
            return
        if new:
            print(
                f"plan_guard: {len(new)} weights nobody planned would add {more / 1e6:.0f} MB at 8 bits, too much to add unasked"
            )
        else:
            return
    groups = collections.OrderedDict()
    for n, ty, b, _ in low:
        g = groups.setdefault((re.sub(r"\d+", "N", n), ty), [0, 0, next((w for rx, w in ok if re.search(rx, n)), None)])
        g[0] += 1
        g[1] += b
    for (n, ty), (c, b, why) in groups.items():
        print(
            f"{'known' if why else 'NOT PLANNED'}: {c:4} x {n} at {ty}, {b / 1e6:.1f} MB" + (f" ({why})" if why else "")
        )
    lost = sum(g[0] for g in groups.values() if not g[2])
    print(
        f"plan_guard: {os.path.basename(a.file)}: {len(plan)} planned; {len(low)} unplanned weights under 8 bits, {lost} of them not named by --ok; {high} unplanned at 8 bits or more"
    )
    sys.exit(1 if lost else 0)


if __name__ == "__main__":
    main()
