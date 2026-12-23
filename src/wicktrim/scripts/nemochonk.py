#!/usr/bin/env python3
"""NemoChonk (Mistral 5 Nano, mistralai/NemoChonk-Nano-95B-A7B-Preview) in PyTorch, so that it can be measured.

Mistral ships params.json and its own tensor names, with no Transformers class. The layers here are the ones in Hugging Face's
draft (huggingface/transformers PR 52217 by vasqu, Apache-2.0; pinned below, it is not finished and may change). This file adds:

  load(dir)      straight from Mistral's files into Mistral5NemochonkForCausalLM, text only (no vision, no MTP guesser). There is
                 no converted copy on disk. Every tensor in the files must be used or be on the known skip list.
  MXFP4Tensor    the experts stay as shipped (4 bits, frozen; about 48 GB, against 180 GB unpacked) and gradients still flow
                 through them: each use unpacks to BF16, exactly, and unpacks again in the backward pass instead of keeping the
                 copy. It looks like a normal 3D weight ([experts, out, in]), so hess_hf.py reads it as it is.

  pip install "git+https://github.com/huggingface/transformers@793e698992c59d7ccf369ae999b24f2d3244f957"
  nemochonk.py --check-headers headers.json --params params.json    names and shapes against the real files, no weights
  nemochonk.py --prepare DIR [--gguf model.gguf]    write config.json beside params.json (AutoConfig needs it; load() doesn't), and
                 with --gguf that file's chat template and start and end marks, so calib_text.py can write chats with
                 --tokenizer DIR (Mistral ships no template)

Also needs accelerate, safetensors, PyTorch 2.9 or newer, and jinja2 3.1.6 or newer for the chat template. Without fla-core,
triton and einops a backward pass over 2048 words takes 127.6 GB instead of 99.7 GB.

Weights that Mistral serves in FP8 (attention, shared experts, dense layers) are read from their BF16 originals, as NVIDIA's
Automodel does. Training and healing this model are in Bob, where this file started (pull request 514)."""

import argparse, json, math, os, re, types

import torch, torch.nn as nn, torch.nn.functional as F

TRANSFORMERS_PIN = "793e698992c59d7ccf369ae999b24f2d3244f957"
BLOCK = 32  # values that share one scale


def is_native(path):
    """a folder in Mistral's own layout holding this architecture"""
    try:
        p = json.load(open(os.path.join(path, "params.json")))
    except (OSError, ValueError, TypeError):
        return False
    return "hybrid_layer_pattern" in p and "gdp" in p and "moe" in p


def is_model(model):
    return type(model).__name__.startswith("Mistral5Nemochonk")


# ---------------------------------------------------------------- MXFP4 weights that let gradients through

_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_PAIRS = {}


def pow2(e):
    """2 ** e for whole numbers -126..127, exact, straight from the float's bits"""
    return ((e.int() + 127) << 23).view(torch.float32)


def unpack(data, scale, dtype):
    """packed [.., K/2] (low half of a byte first) and scale exponents [.., K/32], both uint8 -> [.., K]"""
    t = _PAIRS.get(data.device)
    if t is None:
        v = torch.tensor(_VALUES + [-x for x in _VALUES])
        b = torch.arange(256)
        t = _PAIRS[data.device] = torch.stack([v[b & 15], v[b >> 4]], -1).to(data.device)
    x = t[data.int()].flatten(-2)
    s = (scale.int() << 23).view(torch.float32)  # the stored byte is the float's own exponent
    return (x.unflatten(-1, (-1, BLOCK)) * s.unsqueeze(-1)).flatten(-2).to(dtype)


class _Linear(torch.autograd.Function):
    """x @ W^T for one packed expert. Backward unpacks again; the weight itself is frozen and gets no gradient."""

    @staticmethod
    def forward(ctx, x, data, scale):
        ctx.save_for_backward(data, scale)
        return F.linear(x, unpack(data, scale, x.dtype))

    @staticmethod
    def backward(ctx, g):
        data, scale = ctx.saved_tensors
        return g @ unpack(data, scale, g.dtype), None, None


class _Grouped(torch.autograd.Function):
    """the same for a run of experts at once: x sorted by expert, offs = where each expert's rows end"""

    @staticmethod
    def forward(ctx, x, data, scale, offs):
        ctx.save_for_backward(data, scale, offs)
        return torch._grouped_mm(x, unpack(data, scale, x.dtype).transpose(1, 2), offs=offs)

    @staticmethod
    def backward(ctx, g):
        data, scale, offs = ctx.saved_tensors
        return torch._grouped_mm(g.contiguous(), unpack(data, scale, g.dtype), offs=offs), None, None, None


class MXFP4Tensor(torch.Tensor):
    """A frozen MXFP4 weight that shows its unpacked shape and dtype. w[e] and w[e, a:b] stay packed, F.linear unpacks for
    the moment of use, and anything else gets a plain unpacked copy (right, but big for a whole layer: 6.4 GB)."""

    @staticmethod
    def __new__(cls, data, scale, dtype=torch.bfloat16):
        shape = (*data.shape[:-1], data.shape[-1] * 2)
        if tuple(scale.shape) != (*shape[:-1], shape[-1] // BLOCK) or shape[-1] % BLOCK:
            raise ValueError(f"MXFP4: data {tuple(data.shape)} and scale {tuple(scale.shape)} do not fit together")
        return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=data.device)

    def __init__(self, data, scale, dtype=torch.bfloat16):
        self._data, self._scale = data, scale

    def __repr__(self):
        return f"MXFP4Tensor({tuple(self.shape)}, device={self.device})"

    def unpacked(self):
        return unpack(self._data, self._scale, self.dtype)

    def __tensor_flatten__(self):
        return ["_data", "_scale"], self.dtype

    @staticmethod
    def __tensor_unflatten__(inner, dtype, size, stride):
        return MXFP4Tensor(inner["_data"], inner["_scale"], dtype)

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear and len(args) >= 2 and isinstance(args[1], cls) and args[1].dim() == 2 and not isinstance(args[0], cls):
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            y = _Linear.apply(args[0], args[1]._data, args[1]._scale)
            return y if bias is None else y + bias
        if func in (torch.Tensor.numpy, torch.Tensor.tolist):
            return func(args[0].unpacked(), *args[1:], **kwargs)
        return super().__torch_function__(func, types_, args, kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        w = args[0] if args else None
        name = func._schema.name
        if isinstance(w, cls):
            both = lambda f, dtype=None: cls(f(w._data), f(w._scale), dtype or w.dtype)
            if name in ("aten::detach", "aten::alias"):
                return both(lambda t: t)
            if name == "aten::clone":
                return both(torch.clone)
            if name in ("aten::_to_copy", "aten::to"):
                dtype = kwargs.get("dtype") or w.dtype
                dev = kwargs.get("device") or w.device
                if dtype.is_floating_point:
                    return both(lambda t: t.to(dev, non_blocking=bool(kwargs.get("non_blocking"))), dtype)
            if name == "aten::select" and args[1] % w.dim() < w.dim() - 1:
                return both(lambda t: t.select(args[1] % w.dim(), int(args[2])))
            if name == "aten::slice":
                dim = (args[1] if len(args) > 1 else 0) % w.dim()
                if dim < w.dim() - 1:
                    return both(lambda t: func(t, dim, *args[2:]))
            if name == "aten::index" and len(args[1]) == 1 and w.dim() > 1:
                return both(lambda t: t[args[1][0]])  # w[tensor]
        plain = lambda t: t.unpacked() if isinstance(t, cls) else t
        out_of = lambda v: type(v)(out_of(u) for u in v) if isinstance(v, (list, tuple)) else plain(v)
        return func(*out_of(args), **{k: out_of(v) for k, v in kwargs.items()})


# ---------------------------------------------------------------- Mistral's names -> the class's names


def tensor_map(params):
    """[(native names, name in the class, how)], text model only. how: copy, cat (rows joined), conv (cat, then [C, 1, K]),
    read / write / keep (the residual streams' stored logits -> the factors the class holds), experts (one MXFP4 stack)"""
    pat = params["hybrid_layer_pattern"]
    if not re.fullmatch(r"(?:[M*][-E]?)+", pat) or len(pat) != params["n_layers"]:
        raise ValueError(f"NemoChonk: unknown layer pattern {pat!r}")
    out = [
        (["tok_embeddings.weight"], "model.embed_tokens.weight", "copy"),
        (["norm.weight"], "model.norm.weight", "copy"),
        (["output.weight"], "lm_head.weight", "copy"),
        (["wide_residual_readout.read_logit"], "model.hc_head.hc_pre", "read"),
    ]

    def one(a, b, how="copy"):
        out.append(([a], b, how))

    def streams(a, b):
        one(f"{a}.reader.read_logit", f"{b}.hc_pre", "read")
        one(f"{a}.writer.write_logit", f"{b}.hc_post", "write")
        one(f"{a}.writer.discount.retention_logit", f"{b}.hc_res", "keep")

    i = 0
    for n, block in enumerate(re.findall(r"[M*][-E]?", pat)):
        s, d = f"layers.{i}", f"model.layers.{n}"
        at, da = s + ".attention", d + ".self_attn"
        one(s + ".attention_norm.weight", d + ".input_layernorm.weight")
        streams(s + ".attention_connection", d + ".attn_hc")
        if block[0] == "M":
            out.append(([f"{at}.w{x}.weight" for x in "qkv"], da + ".in_proj_qkv.weight", "cat"))
            out.append(([f"{at}.{x}_conv1d.weight" for x in "qkv"], da + ".conv1d.weight", "conv"))
            for a, b in (
                ("wo_gate.weight", "in_proj_z.weight"),
                ("w_beta.weight", "in_proj_b.weight"),
                ("w_decay.weight", "in_proj_a.weight"),
                ("wo.weight", "out_proj.weight"),
                ("o_norm.weight", "norm.weight"),
                ("decay.A_log", "A_log"),
                ("decay.dt_bias", "dt_bias"),
            ):
                one(f"{at}.{a}", f"{da}.{b}")
        else:
            for x in "qkvo":
                one(f"{at}.w{x}.weight", f"{da}.{x}_proj.weight")
            for a, b in (
                ("wq_b.weight", "wq_b.weight"),
                ("wk.weight", "wk.weight"),
                ("weights_proj.weight", "selector.weights_proj.weight"),
                ("q_input_norm.weight", "q_norm.weight"),
                ("q_input_norm.bias", "q_norm.bias"),
                ("k_norm.weight", "k_norm.weight"),
                ("k_norm.bias", "k_norm.bias"),
            ):
                one(f"{at}.indexer.{a}", f"{da}.indexer.{b}")
        if len(block) == 2:
            f = s if block[1] == "E" else f"layers.{i + 1}"  # a dense layer has its own number, a MoE shares its mixer's
            one(f + ".ffn_norm.weight", d + ".post_attention_layernorm.weight")
            streams(f + ".ffn_connection", d + ".ffn_hc")
            if block[1] == "-":
                one(f + ".ffn.ffn.w1.weight", d + ".mlp.up_proj.weight")
                one(f + ".ffn.ffn.w2.weight", d + ".mlp.down_proj.weight")
            else:
                m = d + ".mlp"
                one(f + ".shortcut_moe_reader.read_logit", m + ".hc.hc_pre", "read")
                for a, b in (
                    ("gate.weight", "gate.weight"),
                    ("router_biases", "gate.e_score_correction_bias"),
                    ("shortcut_moe_pre_norm.weight", "norm.weight"),
                    ("routed_expert_down_proj.weight", "fc1_latent_proj.weight"),
                    ("routed_expert_up_proj.weight", "fc2_latent_proj.weight"),
                    ("routed_expert_norm.weight", "latent_norm.weight"),
                    ("shared_experts.w1.weight", "shared_experts.up_proj.weight"),
                    ("shared_experts.w2.weight", "shared_experts.down_proj.weight"),
                ):
                    one(f"{f}.{a}", f"{m}.{b}")
                for w, b in (("w1", "up_proj"), ("w2", "down_proj")):
                    out.append(([f"{f}.experts.{e}.{w}.weight" for e in range(params["moe"]["num_experts"])], f"{m}.experts.{b}", "experts"))
        i += len(block)
    return out


SKIP = re.compile(r"^(mtp_|vision_encoder\.|patch_merger\.|pre_mm_projector_norm\.|vision_language_adapter\.)|\.qscale_weight$")


def check_names(tmap, names):
    """every tensor the class needs is in the files, and every tensor in the files is used or known to be left out"""
    want = {n for src, _, how in tmap for n in src} | {n + "_scale" for src, _, how in tmap if how == "experts" for n in src}
    miss = sorted(want - set(names))
    extra = sorted(n for n in set(names) - want if not SKIP.search(n))
    if miss or extra:
        raise ValueError(f"NemoChonk: {len(miss)} tensors missing {miss[:4]}, {len(extra)} not known {extra[:4]}")


def config(params):
    """the text config, from params.json; the checks on what the class can run are in Hugging Face's convert_config"""
    from transformers.models.mistral5_nemochonk.convert_mistral5_nemochonk_to_hf import convert_config

    c = convert_config(params).text_config
    c.architectures = ["Mistral5NemochonkForCausalLM"]
    c.dtype = torch.bfloat16
    if getattr(c, "quantization_config", None) is not None:
        del c.quantization_config
    return c


def _convert(how, ts, params):
    if how == "copy":
        return ts[0]
    if how == "cat":
        return torch.cat(ts)
    if how == "conv":
        return torch.cat(ts).unsqueeze(1)
    x = ts[0].float()
    if how == "read":
        return x.sigmoid()
    if how == "write":
        return 2 * x.sigmoid()
    if how == "keep":
        return 1 - params["residual"]["wide_residual"]["retention"]["max_forget"] * (-x).sigmoid()
    raise ValueError(how)


class Files:
    """the safetensors files of a folder as one name -> tensor lookup"""

    def __init__(self, path):
        from safetensors import safe_open

        self.at = {}
        for f in sorted(os.listdir(path)):
            if f.endswith(".safetensors"):
                h = safe_open(os.path.join(path, f), "pt")
                for k in h.keys():
                    self.at[k] = h
        if not self.at:
            raise ValueError(f"NemoChonk: no safetensors files in {path}")

    def __call__(self, name):
        return self.at[name].get_tensor(name)


KEEP_FP32 = re.compile(r"(A_log|dt_bias|hc_pre|hc_post|hc_res|e_score_correction_bias|gate\.weight|lm_head\.weight)$")  # as the class asks


def load(path, dev="cuda", dtype=None, devices=1, experts="packed", attn="sdpa", log=print):
    """The model from Mistral's folder. experts: "packed" (as shipped, frozen) or "full" (unpacked to
    dtype, about 180 GB for Nano). devices > 1 spreads whole layers over that many cards."""
    from transformers import Mistral5NemochonkForCausalLM

    params = json.load(open(os.path.join(path, "params.json")))
    files = Files(path)
    tmap = tensor_map(params)
    check_names(tmap, files.at)
    dtype = dtype or (torch.bfloat16 if str(dev).startswith("cuda") else torch.float32)
    cfg = config(params)
    cfg.dtype = dtype
    cfg._attn_implementation = attn
    with torch.device("meta"):
        model = Mistral5NemochonkForCausalLM(cfg)
    where = lambda name: torch.device(dev)
    cards = None
    if devices > 1:
        sizes = [6 if t == "sparse" else 1 for t in cfg.mlp_layer_types]
        total = sum(sizes)
        run = 0
        card = []
        for x in sizes:
            card.append(min(devices - 1, int((run + x / 2) * devices / total)))
            run += x
        cards = {
            "model.embed_tokens": 0,
            **{f"model.layers.{i}": c for i, c in enumerate(card)},
            "model.hc_head": devices - 1,
            "model.norm": devices - 1,
            "lm_head": devices - 1,
        }

        def where(name):
            return torch.device("cuda", next(c for k, c in cards.items() if name == k or name.startswith(k + ".")))

    for src, dst, how in tmap:
        mod, leaf = model.get_submodule(dst.rpartition(".")[0]), dst.rpartition(".")[2]
        old = getattr(mod, leaf)
        to = where(dst)
        if how == "experts":
            a, b = files(src[0]), files(src[0] + "_scale")
            data = torch.empty((len(src), *a.shape), dtype=torch.uint8, device=to)
            scale = torch.empty((len(src), *b.shape), dtype=torch.uint8, device=to)
            for e, n in enumerate(src):
                data[e].copy_(files(n))
                scale[e].copy_(files(n + "_scale"))
            new = MXFP4Tensor(data, scale, dtype)
            if experts == "full":
                new = torch.stack([new[e].unpacked() for e in range(len(src))])
        else:
            new = _convert(how, [files(n) for n in src], params).to(to, torch.float32 if KEEP_FP32.search(dst) else dtype)
        if tuple(new.shape) != tuple(old.shape):
            raise ValueError(f"NemoChonk: {dst} is {tuple(new.shape)} in the files, the class wants {tuple(old.shape)}")
        if leaf in mod._buffers:
            mod._buffers[leaf] = new
        else:
            setattr(mod, leaf, nn.Parameter(new, requires_grad=not isinstance(new, MXFP4Tensor)))
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if left:
        raise ValueError(f"NemoChonk: {len(left)} weights were not filled, e.g. {left[:3]}")
    for layer in model.model.layers:
        if hasattr(layer.mlp, "experts"):
            layer.mlp.experts.forward = types.MethodType(experts_forward, layer.mlp.experts)
    if cards:
        from accelerate import dispatch_model

        model = dispatch_model(model, device_map=cards)
    model.eval()
    model._native = os.path.abspath(path)
    n = sum(p.numel() for p in model.parameters())
    gb = sum((p._data.numel() + p._scale.numel()) if isinstance(p, MXFP4Tensor) else p.numel() * p.element_size() for p in model.parameters()) / 1e9
    log(f"NemoChonk: {n / 1e9:.2f}B weights in {gb:.1f} GB, experts {experts}, {dtype}", flush=True)
    return model


# ---------------------------------------------------------------- the experts, many at a time

CHUNK_BYTES = 2**30  # unpacked weights alive at once


def experts_forward(self, x, idx, weights):
    """The class's expert loop with the rows sorted by expert, a run of experts per matrix product. Same sums."""
    tap = getattr(self, "tap", None)
    T, k = idx.shape
    E = self.num_experts
    with torch.no_grad():
        order = torch.argsort(idx.reshape(-1), stable=True)
        ends = torch.bincount(idx.reshape(-1), minlength=E).cumsum(0)
        tok = order // k
        stops = [0, *ends.tolist()]
    out = torch.zeros_like(x)
    w = weights.reshape(-1)[order]
    step = max(1, CHUNK_BYTES // (self.up_proj[0].numel() * x.element_size()))
    for a in range(0, E, step):
        b = min(E, a + step)
        lo, hi = stops[a], stops[b]
        if lo == hi:
            continue
        offs = (ends[a:b] - lo).to(torch.int32)

        def mul(v, W):
            W = W[a:b]
            y = _Grouped.apply(v, W._data, W._scale, offs) if isinstance(W, MXFP4Tensor) else torch._grouped_mm(v, W.transpose(1, 2), offs=offs)
            return y

        up = mul(x[tok[lo:hi]], self.up_proj)
        down = mul(self.act_fn(up).contiguous(), self.down_proj)
        if tap is not None:
            tap(up, down, idx.reshape(-1)[order[lo:hi]])  # nemochonk_mjf.py measures here
        out = out.index_add(0, tok[lo:hi], (down * w[lo:hi, None]).to(out.dtype))
    return out


def check_headers(params, headers):
    """names and shapes of the real files ({name: [dtype, shape, ..]}) against the class, with no weights read"""
    from transformers import Mistral5NemochonkForCausalLM

    tmap = tensor_map(params)
    check_names(tmap, headers)
    with torch.device("meta"):
        model = Mistral5NemochonkForCausalLM(config(params))
    want = {n: tuple(t.shape) for n, t in [*model.named_parameters(), *model.named_buffers()]}
    got = {}
    for src, dst, how in tmap:
        s = [tuple(headers[n][1]) for n in src]
        if how == "experts":
            got[dst] = (len(s), s[0][0], s[0][1] * 2)
        elif how in ("cat", "conv"):
            got[dst] = (sum(x[0] for x in s), *((1,) if how == "conv" else ()), *s[0][1:])
        else:
            got[dst] = s[0]
    bad = {k: (got.get(k), want.get(k)) for k in {*got, *want} if got.get(k) != want.get(k)}
    if bad:
        raise ValueError(f"NemoChonk: {len(bad)} weights differ, e.g. {list(bad.items())[:4]}")
    return len(got), sum(math.prod(s) for s in got.values())


def prepare(path, gguf_path=None):
    config(json.load(open(os.path.join(path, "params.json")))).save_pretrained(path)
    done = ["config.json"]
    if gguf_path:
        from gguf import GGUFReader

        f = GGUFReader(gguf_path).fields
        get = lambda k: f["tokenizer." + k].contents() if "tokenizer." + k in f else None
        if not get("chat_template"):
            raise SystemExit(f"NemoChonk: {gguf_path} has no chat template")
        word = lambda k: f["tokenizer.ggml.tokens"].contents(int(get(f"ggml.{k}_token_id")))
        json.dump(
            {"bos_token": word("bos"), "eos_token": word("eos"), "chat_template": get("chat_template")},
            open(os.path.join(path, "tokenizer_config.json"), "w"),
            ensure_ascii=False,
            indent=1,
        )
        done.append("tokenizer_config.json")
    print(" and ".join(done) + " written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-headers")
    ap.add_argument("--params")
    ap.add_argument("--prepare")
    ap.add_argument("--gguf")
    a = ap.parse_args()
    if a.check_headers:
        n, k = check_headers(json.load(open(a.params)), json.load(open(a.check_headers)))
        print(f"names and shapes match: {n} weights, {k / 1e9:.2f}B numbers")
    if a.prepare:
        prepare(a.prepare, a.gguf)
