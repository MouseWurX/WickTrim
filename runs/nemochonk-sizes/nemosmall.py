#!/usr/bin/env python3
"""The small steps of nemosmall.sh.
  mixes REF.gguf BASE.gguf FILES_DIR SCRIPTS MIX...   FILES_DIR/MIX.gguf for each: BASE with the mix's parts taken from their levels, every tensor's type checked.
                                      One process, because each read of this model's index takes about 24 s: every file is read once
  choose OUT ROUND1.json MIX...       the smallest mix that beats Xylolabs' 28.2 GB file by 2% on every text (exit 4: none does)
  speed SPEED.tsv                     the middle ratio of the rounds, against our 40 GB file (llama.cpp's own IQ3_XXS types), or the 29.8 GB file when that one was not timed
  report OUT ROUND1.json"""
import json, os, re, sys

import nemorest as N

# what each part costs alone (nemorest, Dec 23; wiki / code KLD): output Q5_K .0011/.0003, embeddings IQ3_XXS .0019/.0022, shared experts Q5_K .0027/.0031 and IQ4_XS .0071/.0068,
# dense layers Q5_K .0015/.0016 and IQ4_XS .0034/.0024, mixing attention Q5_K .0029/.0033 and IQ4_XS .0079/.0083, plain attention Q5_K .0023/.0026. Joining matrices stay at Q8_0: 0.05 GB for .0030
S1 = {"output": "Q5_K", "embeddings": "IQ3_XXS", "shared experts": "Q5_K", "dense layers": "Q5_K", "mixing attention": "Q5_K"}
S2 = {**S1, "mixing attention": "IQ4_XS"}
S3 = {**S2, "shared experts": "IQ4_XS", "dense layers": "IQ4_XS", "plain attention": "Q5_K"}
MIX = {"S1": S1, "S2": S2, "S3": S3}
TEXTS = ("wiki-new", "code-c", "code-more"); RIVAL, SAME = "XYLO-IQ2_XXS", "OURS-29.8"


def scores(out, old):
    """{file: {gb, text: {kld, pm, top}}} of this run, and round one's files if our first file came back the same"""
    rd = lambda p: [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8") if l.strip() and l[0] != "#"] if os.path.exists(p) else []
    gb = {n: int(b) / 1e9 for n, b in rd(f"{out}/sizes.tsv")}; K = {t: {r[0]: {"kld": float(r[1]), "pm": float(r[2]), "top": float(r[3])} for r in rd(f"{out}/{t}/kld.tsv")} for t in TEXTS}
    R = {n: {"who": "ours", "gb": g, **{t: K[t][n] for t in TEXTS}} for n, g in gb.items() if all(n in K[t] for t in TEXTS)}
    was = json.load(open(old))["files"]
    if SAME not in R: sys.exit("nemosmall: our 29.8 GB file has no score")
    same = all(abs(R[SAME][t]["kld"] / was[SAME][t]["kld"] - 1) < .01 for t in TEXTS)
    return R, was if same or os.environ.get("DRY") == "1" else {}, same


def main(cmd, *a):
    if cmd == "mixes":
        import threading, time
        import gguf
        ref, base, d, scripts, *names = a; sys.path.insert(0, scripts); import gguf_mix
        real, seen, t0, now, done = gguf.GGUFReader, {}, time.time(), [""], threading.Event()
        def once(p, *k):
            if p not in seen: print(f"reading the index of {os.path.basename(p)}", flush=True); seen[p] = real(p, *k)
            return seen[p]
        def beat():
            while not done.wait(20): p = now[0] + ".new.part"; print(f"mixes: {os.path.basename(now[0])} {os.path.getsize(p) / 1e9 if os.path.exists(p) else 0:.1f} GB, {time.time() - t0:.0f} s", flush=True)
        threading.Thread(target=beat, daemon=True).start(); gguf.GGUFReader = once; X = N.regexes(once(ref)); B = {t.name: t for t in once(base).tensors}
        for m in names:
            now[0] = f"{d}/{m}.gguf"
            if os.path.exists(now[0]): continue
            by = {}
            for g, t in MIX[m].items(): by.setdefault(t, []).append(f"(?:{X[g]})")
            gguf_mix.mix(base, now[0] + ".new", [(f"{d}/{t}.gguf", "|".join(r)) for t, r in by.items()]); T = {t.name: t for t in real(now[0] + ".new").tensors}; n = 0
            if set(T) != set(B): sys.exit("nemosmall: the mix holds other tensors than our file")
            for k, t in T.items():
                want = next((ty for g, ty in MIX[m].items() if re.search(X[g], k)), None); n += want is not None
                if t.tensor_type.name != (want or B[k].tensor_type.name) or (want is None and int(t.n_bytes) != int(B[k].n_bytes)): sys.exit(f"nemosmall: {k} is {t.tensor_type.name}, not {want or B[k].tensor_type.name}")
            os.replace(now[0] + ".new", now[0]); print(f"{m}: {n} of {len(T)} tensors changed, {os.path.getsize(now[0])} bytes", flush=True)
        done.set()
    elif cmd == "choose":
        R, was, same = scores(a[0], a[1])
        if not was: print("NOT THE SAME TEST as round one: Xylolabs' scores can't be used"); sys.exit(4)
        ok = [m for m in a[2:] if m in R and all(R[m][t]["kld"] <= .98 * was[RIVAL][t]["kld"] for t in TEXTS)]
        if not ok: sys.exit(4)
        print(min(ok, key=lambda m: R[m]["gb"]))
    elif cmd == "speed":
        import statistics as st
        R = {}
        for l in open(a[0]): i, n, v = l.rstrip("\n").split("\t"); R.setdefault(i, {})[n] = [float(x) for x in v.split()]
        names = list(dict.fromkeys(n for r in R.values() for n in r)); to = "OURS-40" if "OURS-40" in names else SAME
        for n in names:
            P = [r for r in R.values() if n in r and to in r]
            if P: w, p = (st.median(r[n][k] / r[to][k] for r in P) for k in (0, 1)); print(f"speed of {n}: write {st.median(r[n][0] for r in P):.0f} t/s, {w:.1%} of {to}'s, prompt {p:.1%}, {len(P)} rounds" + ("" if w >= .90 else "  UNDER 90%"))
    elif cmd == "report":
        R, was, same = scores(*a); A = {**{n: r for n, r in was.items() if n not in R}, **R}
        print("our 29.8 GB file came back " + ("the same as in round one, so both rounds are one test" if same else "DIFFERENT from round one: only this run's files are shown"))
        print(f"{'file':18}{'GB':>7}" + "".join(f"{t:>12}{'+-':>8}{'top':>7}" for t in TEXTS))
        for n, r in sorted(A.items(), key=lambda x: x[1]["gb"]): print(f"{n:18}{r['gb']:7.2f}" + "".join(f"{r[t]['kld']:12.4f}{r[t]['pm']:8.4f}{r[t]['top']:7.1f}" for t in TEXTS))
        for n in R:
            for m, s in was.items():
                if s["who"] != "ours" and abs(R[n]["gb"] / s["gb"] - 1) < .14: print(f"{n} against {m} ({R[n]['gb'] - s['gb']:+.2f} GB): " + ", ".join(f"{t} {abs(1 - R[n][t]['kld'] / s[t]['kld']):.0%} {'less' if R[n][t]['kld'] < s[t]['kld'] else 'MORE'}" for t in TEXTS))
        json.dump({"files": A, "same_test": same, "mixes": MIX}, open(f"{a[0]}/result.json", "w"), indent=1)
    else: sys.exit(__doc__)


if __name__ == "__main__": main(*sys.argv[1:])
