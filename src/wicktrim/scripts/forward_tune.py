#!/usr/bin/env python3
"""Forward tune: win back some drift in a finished file by turning the volume of its channels, with forward passes only.

    python forward_tune.py --bin llama.cpp/build/bin --full full-bf16.gguf --squeezed ours.gguf --calib read.txt --check judge.txt
        --neutral other.txt --work tmp --out tuned.gguf --report tune.json

No training and no gradients. A squeezed matrix changes how loud each channel of the next matrix's input is. So:
  1. llama-imatrix reads --calib with the full model and with the squeezed file, and gives the mean square of every input channel;
  2. each channel gets a gain, (full / squeezed) ^ (damp / 2) of its mean square, kept between --clamp-lo and --clamp-hi;
  3. the gain is folded in where it costs nothing at run time: into the F32 norm in front of the matrices, and for ffn_down's input
     into the scale fields of ffn_up's blocks, one row a channel (SCALE_FIELDS);
  4. llama-perplexity measures the drift on --check. The round is kept if it fell by --min-gain, and the next round starts from there.
     The first round that does not help ends the run.
Types, layout and size stay as they were, so the speed can't change; llama-bench checks it. --neutral is measured only at the end.
Use three different texts, and judge the result on a fourth that nothing has read.

The tuned file belongs to the exact file it was made from: round the weights again and the tune has to be done again too.
What it did for us is in docs/studies.md: a little on a rough 2-bit file and nothing on two Qwen 4 files (study 12), and 11% less drift on
Wikipedia text and 2% to 4% less on code for a 3-bit Glimmer file, which we released (study 41).

The idea of folding closed-form gains into a finished file, checked in pairs and rolled back on a loss, is from Lin Yao's FWSP paper
(arXiv 2611.34612). The paper has no public code; this is our own."""
import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

# where a block keeps its f16 scales, per type: scaling each of them by g scales the block's weights by g
SCALE_FIELDS = {
    "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0],
    "Q2_K": [80, 82], "Q3_K": [108], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208],
    "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0], "IQ3_S": [0], "IQ1_S": [0], "IQ4_NL": [0], "IQ4_XS": [0],
}


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def run(a, name, args, out):
    """one llama.cpp tool, its output to a file"""
    exe = next((p for p in (os.path.join(a.bin, name + ".exe"), os.path.join(a.bin, name)) if os.path.exists(p)), None)
    if not exe:
        sys.exit(f"forward_tune: no {name} in {a.bin}")
    with open(out, "w", encoding="utf-8", errors="replace") as f:
        code = subprocess.run([exe, *map(str, args)], stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        with open(out, encoding="utf-8", errors="replace") as f:
            sys.exit(f"forward_tune: {name} failed ({code}):\n{f.read()[-1500:]}")


def remove(path):
    gc.collect()   # Windows can't remove a file that a reader still has open
    os.remove(path)


# ---- reading: how loud is each channel

def probe(a, model, out):
    """{matrix: mean square of each input channel} on the --calib text"""
    if not os.path.exists(out):
        run(a, "llama-imatrix", ["-m", model, "-f", a.calib, "-c", a.ctx, "--chunks", a.chunks, "-ngl", a.ngl, "--process-output", "-o", out + ".part.gguf"], out + ".log")
        os.replace(out + ".part.gguf", out)
    import gguf
    squares, count = {}, {}
    for t in gguf.GGUFReader(out).tensors:
        if t.name.endswith(".in_sum2"):
            squares[t.name[:-8]] = np.array(t.data, np.float64).reshape(-1)
        elif t.name.endswith(".counts"):
            count[t.name[:-7]] = float(np.array(t.data, np.float64).reshape(-1)[0])
    return {n: s / count[n] for n, s in squares.items() if count.get(n, 0) > 0}


def gains(full, squeezed, damp, lo, hi):
    """what each channel has to be multiplied by to sound as it does in the full model, damped and kept within bounds"""
    return np.clip(np.sqrt(np.maximum(full, 1e-20) / np.maximum(squeezed, 1e-20)) ** damp, lo, hi)


def plan_edits(names, full, squeezed, gain):
    """{weight: (how, gains)}. names: {weight: number of values}. An edit goes to whatever makes the channel, so nothing is added to the file"""
    edits = {}
    first = lambda *ns: next((n for n in ns if n in full and n in squeezed), None)
    layers = 1 + max((int(m[1]) for m in (re.match(r"blk\.(\d+)\.", n) for n in names) if m), default=-1)
    for i in range(layers):
        w = lambda part: f"blk.{i}.{part}.weight"
        src = first(*map(w, ("attn_qkv", "attn_q", "attn_gate", "attn_k", "attn_v")))
        if src and w("attn_norm") in names:   # the norm in front of attention
            edits[w("attn_norm")] = ("norm", gain(full[src], squeezed[src]))
        src = first(*map(w, ("ffn_up", "ffn_gate", "ffn_gate_inp", "ffn_up_shexp")))
        norm = next((n for n in map(w, ("post_attention_norm", "ffn_norm")) if n in names), None)
        if src and norm:                      # the norm in front of the feed-forward part
            edits[norm] = ("norm", gain(full[src], squeezed[src]))
        src = first(w("ffn_down"))
        if src and w("ffn_up") in names:      # ffn_down reads act(gate) * up, so its channels are ffn_up's rows
            edits[w("ffn_up")] = ("rows", gain(full[src], squeezed[src]))
        src, norm = first(w("ssm_out")), w("ssm_norm")
        if src and norm in names:             # linear attention: one norm serves every head
            g = gain(full[src], squeezed[src])
            if g.size % names[norm] == 0:
                edits[norm] = ("norm", np.exp(np.log(g.reshape(-1, names[norm])).mean(0)))
    src = first("output.weight", "token_embd.weight")
    if src and "output_norm.weight" in names:
        edits["output_norm.weight"] = ("norm", gain(full[src], squeezed[src]))
    return edits


# ---- writing: fold the gains into the file

def scale_rows(kind, block_bytes, rows, data, g):
    """multiply row i of a matrix by g[i], in place in its bytes. False if the type keeps its scales in a way we don't know"""
    if len(g) != rows:
        raise ValueError(f"{len(g)} gains for {rows} rows")
    if kind not in SCALE_FIELDS:
        return False
    blocks = data.reshape(rows, -1, block_bytes)
    for at in SCALE_FIELDS[kind]:
        old = np.ascontiguousarray(blocks[:, :, at:at + 2]).view(np.float16)[..., 0]
        blocks[:, :, at:at + 2] = (old.astype(np.float32) * g[:, None].astype(np.float32)).astype(np.float16)[..., None].view(np.uint8)
    return True


def apply_edits(src, dst, edits):
    """a copy of src with the edits in it -> how many were made, and the ones that could not be"""
    import gguf
    patches, skipped = [], []
    for t in gguf.GGUFReader(src).tensors:
        if t.name not in edits:
            continue
        (how, g), kind, data = edits[t.name], t.tensor_type.name, np.array(t.data)
        if how == "norm" and kind == "F32":
            data.reshape(-1)[:] *= g.astype(np.float32)
        elif how == "norm" or not scale_rows(kind, gguf.GGML_QUANT_SIZES[t.tensor_type][1], int(t.shape[1]), data, g):
            skipped.append(f"{t.name} ({kind})")
            continue
        patches.append((t.data_offset, data.tobytes()))
    shutil.copyfile(src, dst + ".part")
    with open(dst + ".part", "r+b") as f:
        for at, b in patches:
            f.seek(at)
            f.write(b)
    os.replace(dst + ".part", dst)
    return len(patches), skipped


# ---- measuring

def parse_kld(text):
    """the mean KLD, its error, and the KLD of each piece worked back from the running mean"""
    m = re.search(r"Mean\s+KLD:\s+(-?[\d.]+)\s+±\s+([\d.]+)", text)
    if not m:
        sys.exit("forward_tune: no Mean KLD in the output of llama-perplexity")
    mean = [float(x) for x in re.findall(r"^\s*\d+\s+[\d.]+ ±\s+[\d.]+\s+-?[\d.]+ ±\s+[\d.]+\s+(-?[\d.]+) ±", text, re.M)]
    return {"kld": float(m[1]), "pm": float(m[2]), "pieces": [(i + 1) * v - i * (mean[i - 1] if i else 0) for i, v in enumerate(mean)]}


def kld(a, model, text, base, tag):
    out = os.path.join(a.work, f"kld-{tag}.log")
    for _ in range(3):   # the tool sometimes loses its last lines at exit: run it again
        if os.path.exists(out) and "Mean    KLD" in open(out, encoding="utf-8", errors="replace").read():
            break
        run(a, "llama-perplexity", ["-m", model, "-f", text, "-c", a.kld_ctx, "-ngl", a.ngl, "--kl-divergence-base", base, "--kl-divergence"], out)
    with open(out, encoding="utf-8", errors="replace") as f:
        return parse_kld(f.read())


def full_odds(a, text, tag):
    """the full model's next-word odds on a text, which every file is compared with"""
    base = os.path.join(a.work, f"base-{tag}.kld")
    if not os.path.exists(base):
        run(a, "llama-perplexity", ["-m", a.full, "-f", text, "-c", a.kld_ctx, "--chunks", a.kld_chunks, "-ngl", a.ngl, "--kl-divergence-base", base + ".part"], os.path.join(a.work, f"base-{tag}.log"))
        os.replace(base + ".part", base)
    return base


def paired(before, after):
    """mean change from piece to piece, and its standard error"""
    d = np.array(after) - np.array(before)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def bench(a, model, tag):
    """tokens a second, reading and writing"""
    out = os.path.join(a.work, f"bench-{tag}.csv")
    run(a, "llama-bench", ["-m", model, "-ngl", a.ngl, "-fa", "1", "-p", "512", "-n", "128", "-r", a.bench_reps, "-o", "csv"], out)
    with open(out, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    head = next(l for l in lines if l.startswith("build_commit")).split(",")
    rows = [dict(zip(head, (x.strip('"') for x in re.findall(r'"[^"]*"|[^,]+', l)))) for l in lines if l.startswith('"')]
    return tuple(next(float(r["avg_ts"]) for r in rows if int(r[k]) > 0) for k in ("n_prompt", "n_gen"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", required=True, help="llama.cpp's folder with llama-imatrix, llama-perplexity and llama-bench")
    ap.add_argument("--gguf-py", default="", help="llama.cpp's gguf-py folder, if the gguf package is not installed")
    ap.add_argument("--full", required=True, help="the full model (BF16 or F16 GGUF)")
    ap.add_argument("--squeezed", required=True, help="the file to tune, made from --full")
    ap.add_argument("--calib", required=True, help="text the gains are worked out from")
    ap.add_argument("--check", required=True, help="other text, which decides whether a round is kept")
    ap.add_argument("--neutral", "--wiki", required=True, help="a third text, measured only at the end")
    ap.add_argument("--neutral-base", "--wiki-base", default="", help="the full model's saved odds on --neutral, if there already")
    ap.add_argument("--work", required=True, help="folder for the logs and the copies")
    ap.add_argument("--out", required=True, help="the tuned file. Not written if no round helped")
    ap.add_argument("--report", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--damp", type=float, default=0.5, help="how much of the way to go in one round (1 = all)")
    ap.add_argument("--clamp-lo", type=float, default=0.8)
    ap.add_argument("--clamp-hi", type=float, default=1.25)
    ap.add_argument("--min-gain", type=float, default=0.005, help="the part of the drift a round must take off to be kept")
    ap.add_argument("--ctx", default="512")
    ap.add_argument("--chunks", default="64", help="pieces of --ctx tokens to read")
    ap.add_argument("--kld-ctx", default="2048")
    ap.add_argument("--kld-chunks", default="32")
    ap.add_argument("--bench-reps", default="3")
    ap.add_argument("--ngl", default="99", help="layers on the graphics card")
    a = ap.parse_args()
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    import gguf
    os.makedirs(a.work, exist_ok=True)
    at = lambda name: os.path.join(a.work, name)
    check, neutral = full_odds(a, a.check, "check"), a.neutral_base or full_odds(a, a.neutral, "neutral")

    first = best = kld(a, a.squeezed, a.check, check, "check-0")
    log(f"before: check KLD {first['kld']:.6f}")
    full, now, rounds = probe(a, a.full, at("probe-full.gguf")), a.squeezed, []
    gain = lambda f, s: gains(f, s, a.damp, a.clamp_lo, a.clamp_hi)
    for i in range(1, a.rounds + 1):
        names = {t.name: int(t.n_elements) for t in gguf.GGUFReader(now).tensors}
        edits = plan_edits(names, full, probe(a, now, at(f"probe-{i - 1}.gguf")), gain)
        new = at(f"tuned-{i}.gguf")
        made, skipped = apply_edits(now, new, edits)
        k = kld(a, new, a.check, check, f"check-{i}")
        diff, err = paired(best["pieces"], k["pieces"])
        keep = k["kld"] < best["kld"] * (1 - a.min_gain)
        rounds.append({"round": i, "edits": made, "skipped": skipped, "check_kld": k["kld"], "change": diff, "change_pm": err, "kept": keep})
        log(f"round {i}: {made} edits ({len(skipped)} skipped), check KLD {k['kld']:.6f} (best {best['kld']:.6f}), change {diff:.6f} ± {err:.6f}, {'kept' if keep else 'dropped'}")
        if not keep:
            remove(new)
            break
        if now != a.squeezed:
            remove(now)
        now, best = new, k

    report = {"kept": now != a.squeezed, "check_kld": [first["kld"], best["kld"]], "rounds": rounds}
    if report["kept"]:
        before, after = kld(a, a.squeezed, a.neutral, neutral, "neutral-before"), kld(a, now, a.neutral, neutral, "neutral-after")
        diff, err = paired(before["pieces"], after["pieces"])
        old, new = bench(a, a.squeezed, "before"), bench(a, now, "after")
        report.update(neutral_kld=[before["kld"], after["kld"]], neutral_change=diff, neutral_change_pm=err, tokens_a_second={"before": old, "after": new})
        shutil.copyfile(now, a.out)
        remove(now)
        log(f"check drift {first['kld']:.4f} -> {best['kld']:.4f}; neutral drift {before['kld']:.4f} -> {after['kld']:.4f} (change {diff:.4f} ± {err:.4f}, {'a real gain' if diff < -2 * err else 'inside the noise or worse'})")
        log(f"speed: reading {new[0] / old[0]:.3f}x, writing {new[1] / old[1]:.3f}x of the file before (same bytes)")
    else:
        log("no round lowered the drift, so there is no tuned file")
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
