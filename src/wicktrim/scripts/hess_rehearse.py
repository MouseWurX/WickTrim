#!/usr/bin/env python3
"""Before a big download: does the statistics pass fit this card, and how long will it and the rounding take?

  hess_rehearse.py CONFIG.json MODEL_BYTES TOKENIZER_DIR WORKDIR
                   [--layers 4 --chunks 128 --ctx 2048 --rows 8 --round-batch 64 --max-hours 1.5]

Makes a model of the real widths with a few layers of random weights (the n-gram table cut to a small one), runs the real
hess_hf.py --by-layer on it, rounds one batch of its experts with iq_round.py, and adds up. The real model's bytes plus
what the pass held on top of its weights must fit the card with 4 GB to spare, and the time for every layer must stay
under --max-hours. "sweeps" in its last line is how many sweeps of rounding fit that time.
"""

import argparse, json, os, re, shutil, subprocess, sys, time

import numpy as np
import torch


def make(cfg_path, tok_dir, out, n_layers, seed=0, small=None):
    """a random model of the config's widths at out/hf and its weights as out/ref.gguf (names blk.N.*). Returns its bytes"""
    import gguf
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    os.makedirs(out + "/cfg", exist_ok=True)
    shutil.copyfile(cfg_path, out + "/cfg/config.json")
    whole = AutoConfig.from_pretrained(out + "/cfg")
    c = getattr(whole, "text_config", None) or whole
    full = c.num_hidden_layers
    c.num_hidden_layers = n_layers
    for k, v in list(vars(c).items()):  # one entry a layer (layer types, rope per layer): the first few
        if isinstance(v, list) and len(v) == full:
            setattr(c, k, v[:n_layers])
    if getattr(c, "ngram_vocab_size_base", None):
        c.ngram_vocab_size_base = 5000
    for k, v in (small or {}).items():
        setattr(c, k, v)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(dev):
            try:
                m = AutoModelForCausalLM.from_config(c)
            except ValueError:
                m = AutoModelForImageTextToText.from_config(whole)  # Glimmer: no text-only class
    finally:
        torch.set_default_dtype(torch.float32)
    m = m.to(torch.bfloat16)
    m.save_pretrained(out + "/hf")
    skip = lambda d, fs: [
        f for f in fs if f == "config.json" or f.startswith(".") or f.endswith((".safetensors", ".index.json"))
    ]
    shutil.copytree(
        tok_dir, out + "/hf", dirs_exist_ok=True, ignore=skip
    )  # the model's own tokenizer files, whatever they are
    w = gguf.GGUFWriter(out + "/ref.gguf", "llama")
    for name, p in m.named_parameters():
        g = re.search(r"layers\.(\d+)\.(.+)$", name)
        if not g or p.dim() not in (2, 3) or re.search(r"visi|visual|image", name):
            continue
        nm = g[2].replace(".weight", "").replace(".", "_")
        v = p.detach().float().cpu().numpy().astype(np.float16)
        if nm.endswith("experts_gate_up_proj"):  # as the converters do: two tensors
            for x, h in zip(("gate", "up"), np.split(v, 2, axis=1)):
                w.add_tensor(f"blk.{g[1]}.ffn_{x}_exps.weight", np.ascontiguousarray(h))
        else:
            w.add_tensor(
                f"blk.{g[1]}."
                + (
                    nm
                    if p.dim() < 3
                    else "ffn_down_exps"
                    if nm.endswith("experts_down_proj")
                    else "ffn_up_exps"
                    if nm.endswith("experts_up_proj")
                    else nm
                )
                + ".weight",
                v,
            )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    b = sum(p.numel() * p.element_size() for p in list(m.parameters()) + list(m.buffers()))
    n_real = c.num_hidden_layers
    del m
    torch.cuda.empty_cache() if dev == "cuda" else None
    return b, n_real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("model_bytes", type=float)
    ap.add_argument("tok")
    ap.add_argument("work")
    for k, v in (("layers", 4), ("chunks", 128), ("ctx", 2048), ("rows", 8), ("round-batch", 64)):
        ap.add_argument("--" + k, type=int, default=v)
    ap.add_argument("--moe-layers", type=int, default=0, help="layers with experts, when not all of them have some")
    ap.add_argument("--round-times", type=float, default=1.0, help="files' worth of rounding")
    ap.add_argument("--max-hours", type=float, default=1.5)
    ap.add_argument("--kind", default="IQ3_XXS")
    ap.add_argument(
        "--also",
        default="",
        help="more types to time at the same sweeps, KIND,KIND: files of another size may round slower",
    )
    ap.add_argument("--small", default="{}", help="config changes (the test's tiny model)")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    W = a.work
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    c = json.load(open(a.config))
    total = c.get("text_config", c)["num_hidden_layers"]
    held, _ = make(a.config, a.tok, W, a.layers, small=json.loads(a.small))
    words = [chr(97 + i % 26) + chr(97 + i // 26 % 26) + str(i % 97) for i in range(5000)]
    rng = np.random.default_rng(0)
    open(W + "/text.txt", "w").write(" ".join(words[i] for i in rng.integers(0, len(words), a.chunks * a.ctx)))
    r = subprocess.run(
        [
            sys.executable,
            here + "/hess_hf.py",
            "--model",
            W + "/hf",
            "--text",
            W + "/text.txt",
            "--out",
            W + "/hess",
            "--chunks",
            str(a.chunks),
            "--ctx",
            str(a.ctx),
            "--no-out",
            "--by-layer",
            str(a.rows),
            "--match-gguf",
            W + "/ref.gguf",
        ],
        capture_output=True,
        text=True,
    )
    open(W + "/hess.log", "w").write(r.stdout + r.stderr)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
        sys.exit("REHEARSAL FAILED: hess_hf.py stopped")
    ls = [
        (float(x[1]), float(x[2] or 0))
        for x in re.findall(r"layer (\d+)/\d+: ([\d.]+) s,.*?(?:peak ([\d.]+) of [\d.]+ GiB)?$", r.stdout, re.M)
    ]
    if len(ls) != a.layers:
        sys.exit(f"REHEARSAL FAILED: {len(ls)} layers timed, not {a.layers}")
    hess_h = sum(t for t, _ in ls) / a.layers * total / 3600
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # through the rounding, on sums the pass just made: one batch of experts' gates (up is the same work, down about it), of up and
    # down where experts have no gate (Nemotron), or, for a model without experts, every matrix of one layer
    import gguf, iq_round

    ts = {t.name: t for t in gguf.GGUFReader(W + "/ref.gguf").tensors}
    moe = [n for n in ts if n.endswith("ffn_gate_exps.weight")]
    per = 3
    if not moe:
        moe = [n for n in ts if n.endswith("ffn_up_exps.weight")][:1]
        moe += [n.replace("_up_", "_down_") for n in moe]
        per = 1
    last = f"blk.{a.layers - 1}."
    use = moe[: 2 if per == 1 else 1] or [
        n
        for n in ts
        if n.startswith(last)
        and len(ts[n].shape) == 2
        and int(ts[n].shape[0]) % 256 == 0
        and os.path.exists(f"{W}/hess/{n}.pt")
    ]
    if not use:
        sys.exit("REHEARSAL FAILED: no matrix to round")

    def timed(kind, sweeps):
        q, bs = gguf.GGML_QUANT_SIZES[getattr(gguf.GGMLQuantizationType, kind)]
        load = dt = 0.0
        for name in use:
            ne = [int(x) for x in ts[name].shape]
            E = ne[2] if moe else 1
            n = min(a.round_batch, E)
            Wt = torch.from_numpy(np.array(ts[name].data, dtype=np.float32)).reshape(E, ne[1], ne[0])[:n]
            raw = np.random.default_rng(0).integers(
                0, 256, (Wt.numel() // q, bs), dtype=np.uint8
            )  # random codes: the longest search
            at = (
                [208] if kind == "Q6_K" else [0, 2] if kind in iq_round.KQ else [0]
            )  # where the type keeps its block scales
            if kind == "MXFP4":
                raw[:, 0] = int(
                    np.clip(round(float(np.log2(max(float(Wt.std()), 1e-30)))) + 126, 1, 254)
                )  # its scale is one byte, a power of two; a random one can overflow
            else:
                for o in at:
                    raw[:, o : o + 2] = np.full(
                        (len(raw), 1), float(Wt.std()) / (512 if kind in iq_round.KQ else 32), np.float16
                    ).view(np.uint8)
            t = time.time()
            iq_round._read.clear()
            Hs, _ = iq_round.hessians(argparse.Namespace(hess=W + "/hess", device=dev), name, None)
            H = Hs(list(range(n)))
            if dev == "cuda":
                torch.cuda.synchronize()
            load += time.time() - t
            t = time.time()
            _, e0, e1 = iq_round.improve(kind, raw, Wt, H, dev, sweeps)
            dt += time.time() - t
            del H, Hs
            if not float(e1.sum()) < float(e0.sum()):
                sys.exit(f"REHEARSAL FAILED: the rounding did not lower the error ({name})")
        # experts: with a gate three tensors a layer, gate and up share their sums, down's are a sixteenth of the size
        return (
            n,
            load,
            dt,
            ((per * E / n * dt + (1.1 if per == 3 else 1) * load) if moe else dt + load)
            * (a.moe_layers or total)
            * a.round_times
            / 3600,
        )

    for sweeps in (4, 3, 2):  # fewer sweeps when four would take too long: most of the gain comes in the first
        n, load, dt, round_h = timed(a.kind, sweeps)
        print(
            f"rehearsal: H_in {sum(t for t, _ in ls) / a.layers:.1f} s a layer, {hess_h:.2f} h for {total}; rounding {dt:.1f} s for {f'{n} experts' if moe else f'{len(use)} matrices'} at {sweeps} sweeps, "
            f"{load:.1f} s to read their sums, {round_h:.2f} h for the model",
            flush=True,
        )
        if hess_h + round_h <= a.max_hours:
            break
    for kind in [k for k in a.also.split(",") if k]:
        print(
            f"rehearsal: {kind} rounds in {timed(kind, sweeps)[3] / a.round_times:.2f} h a file at {sweeps} sweeps",
            flush=True,
        )
    if torch.cuda.is_available():
        card = torch.cuda.mem_get_info()[1]
        extra = max(g for _, g in ls) * 2**30 - held
        need = a.model_bytes + extra
        print(
            f"rehearsal: the model {a.model_bytes / 1e9:.0f} GB + {extra / 1e9:.1f} GB for the pass = {need / 1e9:.0f} GB of the card's {card / 1e9:.0f}"
        )
        if need + 4e9 > card:
            sys.exit("REHEARSAL FAILED: the pass will not fit this card")
    if hess_h + round_h > a.max_hours:
        sys.exit(f"REHEARSAL FAILED: {hess_h + round_h:.1f} h is over --max-hours {a.max_hours}")
    (None if os.environ.get("KEEP") else shutil.rmtree(W))
    print(f"REHEARSAL OK sweeps {sweeps}")


if __name__ == "__main__":
    main()
