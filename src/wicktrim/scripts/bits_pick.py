#!/usr/bin/env python3
"""Spend a byte budget over many parts so the summed estimated loss is as low as it can get. Used by plain_plan.py.

A part is anything that gets its own type, here one weight. Each part has a ladder of options
[{'type', 'bytes', 'err'}], where err is the loss (drift) the part adds at that type. pick() works like a knapsack:
  1. every part starts at its smallest option;
  2. the lower convex hull of each ladder is walked by the best drop in err per extra byte (the Lagrangian path: it is
     optimal at every hull point, where a plain greedy walk on a bumpy ladder can stall);
  3. the room that is left is filled by the best single moves that still fit (any option, not only hull points);
  4. swaps (one part down, another up) while they lower the total, up to max_swaps rounds.
The result is never over budget. It is not a proven optimum, which would need a full knapsack.
"""


def clean_ladder(opts):
    """Sort by bytes, keep only options that are bigger AND better than every smaller one."""
    best = {}
    for o in opts:
        if o["type"] not in best or o["err"] < best[o["type"]]["err"]:
            best[o["type"]] = o
    ladder = sorted(best.values(), key=lambda o: (o["bytes"], o["err"]))
    out = [ladder[0]]
    for o in ladder[1:]:
        if o["bytes"] > out[-1]["bytes"] and o["err"] < out[-1]["err"]:
            out.append(o)
    return out


def hull(ladder):
    """Indexes of the lower convex hull of a clean ladder (err falls ever more slowly per byte)."""
    h = [0]
    for i in range(1, len(ladder)):
        while len(h) >= 2:
            a, b = ladder[h[-2]], ladder[h[-1]]
            c = ladder[i]
            # b is not on the hull if the slope a->c is at least as steep as a->b
            if (a["err"] - c["err"]) * (b["bytes"] - a["bytes"]) >= (a["err"] - b["err"]) * (c["bytes"] - a["bytes"]):
                h.pop()
            else:
                break
        h.append(i)
    return h


def pick(parts, budget, max_swaps=50):
    """parts: [{'name', 'ladder': clean ladder, 'fixed': index or None}]. Sets part['pick']. Returns bytes used."""
    for p in parts:
        p["pick"] = p["fixed"] if p.get("fixed") is not None else 0
    used = sum(p["ladder"][p["pick"]]["bytes"] for p in parts)
    if used > budget:
        return used
    free = [p for p in parts if p.get("fixed") is None]
    hulls = {id(p): hull(p["ladder"]) for p in free}
    pos = {id(p): 0 for p in free}
    # hull walk: one heap would be faster, but parts number in the thousands at most
    while True:
        best, best_gain = None, 0.0
        for p in free:
            h = hulls[id(p)]
            k = pos[id(p)]
            if k + 1 >= len(h):
                continue
            cur, nxt = p["ladder"][h[k]], p["ladder"][h[k + 1]]
            extra = nxt["bytes"] - cur["bytes"]
            if used + extra > budget:
                continue
            gain = (cur["err"] - nxt["err"]) / extra
            if gain > best_gain:
                best, best_gain = p, gain
        if best is None:
            break
        k = pos[id(best)]
        h = hulls[id(best)]
        used += best["ladder"][h[k + 1]]["bytes"] - best["ladder"][h[k]]["bytes"]
        pos[id(best)] = k + 1
        best["pick"] = h[k + 1]
    # fill: best err drop that still fits, any option above the current one
    while True:
        best, best_to, best_drop = None, None, 0.0
        for p in free:
            cur = p["ladder"][p["pick"]]
            for j in range(p["pick"] + 1, len(p["ladder"])):
                o = p["ladder"][j]
                if used + o["bytes"] - cur["bytes"] > budget:
                    break
                drop = cur["err"] - o["err"]
                if drop > best_drop:
                    best, best_to, best_drop = p, j, drop
        if best is None:
            break
        used += best["ladder"][best_to]["bytes"] - best["ladder"][best["pick"]]["bytes"]
        best["pick"] = best_to
    # swaps: one part down, another up, when that still fits and lowers the total (a few rounds at most)
    for _ in range(max_swaps):
        down = [(p, j) for p in free for j in range(p["pick"])]
        best, best_drop = None, 1e-12 * (1 + sum(p["ladder"][p["pick"]]["err"] for p in free))
        for p, j in down:
            freed = p["ladder"][p["pick"]]["bytes"] - p["ladder"][j]["bytes"]
            cost = p["ladder"][j]["err"] - p["ladder"][p["pick"]]["err"]
            for q in free:
                if q is p:
                    continue
                cq = q["ladder"][q["pick"]]
                for k in range(q["pick"] + 1, len(q["ladder"])):
                    o = q["ladder"][k]
                    if used - freed + o["bytes"] - cq["bytes"] > budget:
                        break
                    drop = cq["err"] - o["err"] - cost
                    if drop > best_drop:
                        best, best_drop = (p, j, q, k), drop
        if best is None:
            break
        p, j, q, k = best
        used += (
            p["ladder"][j]["bytes"]
            - p["ladder"][p["pick"]]["bytes"]
            + q["ladder"][k]["bytes"]
            - q["ladder"][q["pick"]]["bytes"]
        )
        p["pick"], q["pick"] = j, k
    return used
