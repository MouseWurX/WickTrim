#!/usr/bin/env python3
"""nemoladder.py order COST.tsv BASE                       the layers, costliest at BASE first
nemoladder.py sides COST.tsv BASE KLD.tsv KLD-CODE.tsv    the down and up prices of COST put on the scale measured with the up experts squeezed alone (UP-<layer>)
nemoladder.py plan REF COST.tsv BASE BYTES OUT.json POOL3.gguf [--two TWO.gguf]
     which pool each expert tensor comes from so the whole file takes at most BYTES; prints gguf_mix.py's --take values (a tensor left out stays as shipped)
nemoladder.py report OUT FILES SIZE...                    the table: our sizes, the ordinary 3-bit file and the public ones"""
import csv, glob, json, os, re, statistics, sys

RX = re.compile(r"^blk\.(\d+)\.ffn_(up|down)_exps\.weight$")
rows = lambda p: [r for r in csv.reader(open(p), delimiter="\t") if r and r[0][0] != "#"]


def order(cost, base):
    c = {}
    for n, t, _, d in rows(cost):
        if t == base: L = int(RX.match(n)[1]); c[L] = c.get(L, 0) + float(d)
    print(*sorted(c, key=lambda L: -c[L]))


def sides(cost, base, *kld):
    got = {}
    for p in kld:
        for r in rows(p): got[r[0]] = got.get(r[0], 0) + float(r[1]) / len(kld)
    C = rows(cost); at = {(int(RX.match(n)[1]), RX.match(n)[2]): float(d) for n, t, _, d in C if t == base}; f = {"up": [], "down": []}
    for k, v in got.items():
        if k.startswith("UP-") and f"PROBE-{k[3:]}" in got:
            L = int(k[3:]); f["up"].append(v / at[L, "up"]); f["down"].append(max(got[f"PROBE-{L}"] - v, 0.02 * v) / at[L, "down"])
    if not f["up"]: sys.exit("nemoladder: no layer with the up experts alone")
    m = {k: statistics.median(v) for k, v in f.items()}; print("measured against priced, up experts x" + f"{m['up']:.3g} ({min(f['up']):.2g} to {max(f['up']):.2g}), down experts x{m['down']:.3g} ({min(f['down']):.2g} to {max(f['down']):.2g})")
    with open(cost, "w") as o: o.writelines(f"{n}\t{t}\t{b}\t{float(d) * m[RX.match(n)[2]]:.6g}\n" for n, t, b, d in C)


def plan(ref, cost, base, total, out, pool3, *two):
    import gguf
    sys.path.insert(0, os.environ["TP"]); import plain_plan
    two = two[1] if two else None; R = {t.name: t for t in gguf.GGUFReader(ref).tensors}; C = {(n, t): (int(b), float(d)) for n, t, b, d in rows(cost)}
    names = sorted({n for n, _ in C}); lad = {n: {base: C[n, base]} for n in names}
    for n in names:
        if R[n].tensor_type.name in lad[n]: sys.exit(f"nemoladder: the release stores {n} at {base}")
        lad[n][R[n].tensor_type.name] = (int(R[n].n_bytes), 0.0)  # as shipped: no drift
    A = {}
    if two:
        for t in gguf.GGUFReader(two).tensors:
            if t.name in lad and t.tensor_type.name not in lad[t.name]:
                k = t.tensor_type.name; A[t.name] = k; lad[t.name][k] = C[t.name, k]
                if int(t.n_bytes) != C[t.name, k][0]: sys.exit(f"nemoladder: {t.name} has another size in the 2-bit file")
    fixed = os.path.getsize(ref) - sum(int(R[n].n_bytes) for n in names); parts, used = plain_plan.plan(lad, int(total) - fixed)
    if used > int(total) - fixed: sys.exit(f"nemoladder: even the smallest types take {(used + fixed) / 1e9:.2f} GB")
    pick = {p["name"]: p["ladder"][p["pick"]] for p in parts}; count = {}
    for n in names:
        t = pick[n]["type"]; count[t] = count.get(t, 0) + 1; src = pool3 if t == base else two if t == A.get(n) else None
        if src: print(f"{src}=^{re.escape(n)}$")
    json.dump({"bytes": used + fixed, "types": count, "drift": sum(p["err"] for p in pick.values()), "tensors": {n: p["type"] for n, p in pick.items()}}, open(out, "w"), indent=1)
    print(f"plan {(used + fixed) / 1e9:.2f} GB, expected drift {sum(p['err'] for p in pick.values()):.4f}, expert tensors " + ", ".join(f"{v} {k}" for k, v in sorted(count.items())), file=sys.stderr)


def report(out, d, *made):
    N = {}
    for t, w in (("kld", "wiki"), ("kld-code", "code"), ("kld-jobs", "jobs")):
        p = f"{out}/{t}/kld.tsv"
        for r in rows(p) if os.path.exists(p) else ():
            if not r[0].startswith(("PROBE", "UP-")): N.setdefault(r[0], {})[w] = {"kld": float(r[1]), "pm": float(r[2]), "top": float(r[3] or 0)}
    pub = lambda a, b, c, e: {"wiki": {"kld": a, "top": b}, "code": {"kld": c, "top": e}}  # Dec 22, same texts (nanoriv-kit)
    L = [(f"W-{s}", f"WickTrim {s} GB", os.path.getsize(f"{d}/W-{s}.gguf") / 1e9) for s in made] + [("POOL3", "all IQ3_XXS, our rounding", 40.0), ("STOCK", "all IQ3_XXS, ordinary", 40.0), ("X-32", "Xylolabs IQ2_XS", 32.44), ("X-44", "Xylolabs IQ3_S", 44.18)]
    N["X3"] = pub(.029788, 93.420, .043688, 95.644); N["U3"] = pub(.047045, 91.599, .049067, 95.754); L += [("X3", "Xylolabs IQ3_XXS", 41.38), ("U3", "Unsloth UD-IQ3_XXS", 41.40)]
    print("file                          size GB  wiki KLD  top word   code KLD  top word   private jobs KLD")
    for k, w, g in sorted(L, key=lambda x: x[2]):
        if k in N and {"wiki", "code"} <= set(N[k]): v = N[k]; print(f"{w:29} {g:7.2f} {v['wiki']['kld']:9.4f}  {v['wiki']['top']:7.1f}%  {v['code']['kld']:9.4f}  {v['code']['top']:7.1f}%   {v['jobs']['kld'] if 'jobs' in v else '-'}")
    def tps(p): return next((float(r["avg_ts"]) for r in csv.DictReader(open(p)) if int(r["n_gen"]) > 0), None)
    sp = {}
    for s in made:
        P = [(f"{out}/speed{i}-W-{s}.csv", f"{out}/speed{i}-STOCK.csv") for i in range(1, 6)]; q = [tps(a) / tps(b) for a, b in P if os.path.exists(a) and os.path.exists(b)]
        if q: sp[s] = {"ratio": statistics.median(q), "tps": statistics.median(tps(a) for a, _ in P if os.path.exists(a))}; print(f"{s} GB writes {sp[s]['tps']:.1f} t/s, {100 * sp[s]['ratio']:.1f}% of the ordinary 3-bit file (middle of {len(q)} rounds)" + ("" if sp[s]["ratio"] >= .97 else ": UNDER THE 97% BAR"))
    if "W-41" in N:
        for k, w in (("X3", "Xylolabs"), ("U3", "Unsloth")): print(f"41 GB against {w}'s 3-bit file, same size: " + ", ".join(f"{abs(1 - N['W-41'][t]['kld'] / N[k][t]['kld']) * 100:.0f}% {'less' if N['W-41'][t]['kld'] < N[k][t]['kld'] else 'MORE'} drift on {t}" for t in ("wiki", "code")))
    json.dump({"scores": N, "speed": sp, "sizes": {k: g for k, _, g in L}}, open(f"{out}/ladder.json", "w"), indent=1)


{"order": order, "sides": sides, "plan": plan, "report": report}[sys.argv[1]](*sys.argv[2:])
