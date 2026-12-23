#!/usr/bin/env python3
"""A made-up NemoChonk of a few MB in Mistral's own layout, for tests: every kind of layer, random weights, packed experts,
FP8 scales, and a small tokenizer in Mistral's format. Our engine's converter reads it like the real one. No downloads: the
settings below are the real params.json's (Mistral, NemoChonk-Nano-95B-A7B-Preview), and tiny_params shrinks the sizes.

  nemochonk_tiny.py --out <dir> [--tekken <the real tekken.json, to be cut to 2,048 words>]"""

import argparse, base64, copy, itertools, json, os

import torch

import nemochonk as NC


def pack(w):
    """nearest MXFP4 for w [.., K]: (data, scale) as unpack reads them. The scale is the smallest whose largest value (6)
    covers the block; one step smaller clips the largest value but rounds the rest finer, and wins when its error is less.
    A weight that came from MXFP4 comes back with the same values."""
    x = w.float().unflatten(-1, (-1, NC.BLOCK))
    top = x.abs().amax(-1)
    e = torch.ceil(torch.log2((top / 6).clamp(min=2.0**-120))).int()
    e = torch.where(6 * NC.pow2(e) < top, e + 1, e)
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=w.device)
    v = torch.tensor(NC._VALUES, device=w.device)
    best = None
    for ee in (e, e - 1):
        s = NC.pow2(ee).unsqueeze(-1)
        c = torch.bucketize((x / s).abs(), mid)
        err = ((v[c] * s - x.abs()) ** 2).sum(-1)
        if best is None:
            best = (err, c, ee)
        else:
            better = err < best[0]
            best = (None, torch.where(better[..., None], c, best[1]), torch.where(better, ee, best[2]))
    code = (best[1] | ((x < 0) & (best[1] > 0)).int() * 8).flatten(-2).to(torch.uint8)
    return code[..., 0::2] | (code[..., 1::2] << 4), (best[2] + 127).clamp(1, 254).to(torch.uint8)


PATTERN = "M-MEM*EMEM*EM-"  # Mistral's own order, short: dense ends, MoE after both mixers, a mixer with no feed-forward


REAL = json.loads(r"""
{"dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1, "rope_theta": 10000.0,
"norm_eps": 1e-05, "vocab_size": 262144, "tied_embeddings": false, "max_position_embeddings": 1048576, "ragged_attention": null,
"nope": "nope", "softmax_tanh_gating": null, "llama_4_scaling": null, "q_lora_rank": null, "qk_rope_head_dim": null,
"qk_nope_head_dim": null, "kv_lora_rank": null, "v_head_dim": null, "ssmax_scaling": false, "lerope": false, "dsa": {"topk":
2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-06,
"fp8_indexer": true, "fp8_kv_cache": true}, "yarn": null, "kv_sharing": null, "moe": {"expert_parallel": 1,
"expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 512, "num_experts_per_tok": 10,
"num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts":
1, "expert_latent_dim": 768, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4",
"renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true, "router_bias_space": "score"}, "vision_encoder":
{"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": 6144, "num_hidden_layers": 30,
"num_attention_heads": 16, "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3,
"image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": true,
"adapter_bias": false, "projector_gelu_tanh_approximate": true}, "layer_naming_convention": "megatron", "ffn_type":
"squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true, "gdp": {"n_qk_heads": 24, "n_v_heads": 24,
"qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus",
"lower_bound": null}, "num_householder": 3}, "residual": {"residual_discount": null, "wide_residual": {"num_residuals": 3,
"wide_embedding": false, "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}}, "quantization":
{"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": true, "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales":
true, "block_size_out": 1, "block_size_in": 32, "quantize_kv_a": false, "qformat_act": "fp8_e4m3", "quantize_attn_projections":
true, "quantize_indexer_q_projection": true}, "converted": {"PackMxfp4RoutedExperts": true}}
""")

SPECIAL = {
    0: "<unk>",
    1: "<s>",
    2: "</s>",
    3: "[INST]",
    4: "[/INST]",
    5: "[AVAILABLE_TOOLS]",
    6: "[/AVAILABLE_TOOLS]",
    7: "[TOOL_RESULTS]",
    8: "[/TOOL_RESULTS]",
    9: "[TOOL_CALLS]",
    10: "[IMG]",
    11: "<pad>",
    12: "[IMG_BREAK]",
    13: "[IMG_END]",
    14: "[PREFIX]",
    15: "[MIDDLE]",
    16: "[SUFFIX]",
    17: "[SYSTEM_PROMPT]",
    18: "[/SYSTEM_PROMPT]",
    19: "[TOOL_CONTENT]",
    24: "[AUDIO]",
    25: "[BEGIN_AUDIO]",
    32: "[ARGS]",
    33: "[CALL_ID]",
    34: "[THINK]",
    35: "[/THINK]",
    36: "[MODEL_SETTINGS]",
    37: "[/MODEL_SETTINGS]",
}
SPLIT = r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""


def tiny_tokenizer(words=2048, special=1000):
    """Mistral's tekken.json: every byte, then common pairs of letters, and the real special words at their real places"""
    letters = "etaoinshrdlucmfwypvbgkjqxz"
    pairs = [a + b for a, b in itertools.product(letters, letters)] + [" " + a for a in letters]
    toks = [(bytes([i]), None) for i in range(256)] + [(x.encode(), x) for x in [f"{i:02d}" for i in range(100)] + pairs]
    toks = toks[: words - special]
    return {
        "config": {"pattern": SPLIT, "num_vocab_tokens": words, "default_vocab_size": words, "default_num_special_tokens": special, "version": "v15"},
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode(), "token_str": s} for i, (b, s) in enumerate(toks)],
        "special_tokens": [{"rank": i, "token_str": SPECIAL.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(special)],
        "model_settings_builder": {
            "reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high", "values": ["low", "high", "max"]},
            "json_schema": {"type": "json_schema", "accepts_none": False, "default": None},
        },
    }


def tiny_params(real=REAL, topk=32, experts=16):
    p = copy.deepcopy(real)
    p.update(
        dim=64,
        n_layers=len(PATTERN),
        head_dim=32,
        hidden_dim=128,
        n_heads=4,
        vocab_size=2048,
        max_position_embeddings=4096,
        hybrid_layer_pattern=PATTERN,
        mtp=None,
    )
    # 8 indexer heads, not 4: with random weights few heads leave many words tied at a score of 0, and engines break ties differently
    p["dsa"].update(topk=topk, n_heads=8, head_dim=16, sharing=",".join("full" if c == "*" else "off" for c in PATTERN))
    p["moe"].update(num_experts=experts, num_experts_per_tok=4, expert_hidden_dim=96, expert_latent_dim=32)
    p["gdp"].update(n_qk_heads=2, n_v_heads=2)  # our engine asks for 128 and 64 wide heads and a kernel of 4, as the real one has
    return p


def shapes(p):
    d, g, m, s = p["dim"], p["gdp"], p["moe"], p["dsa"]
    k, v, h = g["n_qk_heads"] * g["qk_head_dim"], g["n_v_heads"] * g["v_head_dim"], g["num_householder"]
    c, q, kv, lat, ex = g["conv_kernel_size"], p["n_heads"] * p["head_dim"], p["head_dim"], m["expert_latent_dim"], m["expert_hidden_dim"]
    return {
        "M": {
            "wq": (k, d),
            "wk": (h * k, d),
            "wv": (h * v, d),
            "q_conv1d": (k, c),
            "k_conv1d": (h * k, c),
            "v_conv1d": (h * v, c),
            "wo_gate": (v, d),
            "w_beta": (g["n_v_heads"] * h, d),
            "w_decay": (g["n_v_heads"], d),
            "wo": (d, v),
            "o_norm": (v,),
        },
        "*": {
            "wq": (q, d),
            "wk": (kv, d),
            "wv": (kv, d),
            "wo": (d, q),
            "indexer.wq_b": (s["n_heads"] * s["head_dim"], d),
            "indexer.wk": (s["head_dim"], d),
            "indexer.weights_proj": (s["n_heads"], d),
            "indexer.q_input_norm": (d,),
            "indexer.k_norm": (s["head_dim"],),
        },
        "E": {
            "gate": (m["num_experts"], d),
            "shortcut_moe_pre_norm": (d,),
            "routed_expert_down_proj": (lat, d),
            "routed_expert_up_proj": (d, lat),
            "routed_expert_norm": (lat,),
            "shared_experts.w1": (ex, d),
            "shared_experts.w2": (d, ex),
        },
        "-": {"ffn.ffn.w1": (p["hidden_dim"], d), "ffn.ffn.w2": (d, p["hidden_dim"])},
        "w1": (ex, lat),
        "w2": (lat, ex),
    }


def tiny_weights(p, seed=0):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g)
    S = shapes(p)
    d = p["dim"]
    w = {}

    def put(n, shape):
        w[n + ".weight"] = (1 + 0.2 * rnd(*shape) if len(shape) == 1 else rnd(*shape) * (0.5 if "conv1d" in n else shape[-1] ** -0.5)).bfloat16()

    def streams(n):
        w[f"{n}.reader.read_logit"] = rnd(3).bfloat16()
        w[f"{n}.writer.write_logit"] = rnd(3).bfloat16()
        w[f"{n}.writer.discount.retention_logit"] = (4 * rnd(3)).bfloat16()

    put("tok_embeddings", (p["vocab_size"], d))
    w["tok_embeddings.weight"] *= d**0.5
    put("output", (p["vocab_size"], d))
    put("norm", (d,))
    w["wide_residual_readout.read_logit"] = rnd(3).bfloat16()
    for i, c in enumerate(p["hybrid_layer_pattern"]):
        if c in "M*":
            a = f"layers.{i}"
            put(a + ".attention_norm", (d,))
            streams(a + ".attention_connection")
            for n, s in S[c].items():
                put(f"{a}.attention.{n}", s)
            if c == "M":
                h = p["gdp"]["n_v_heads"]
                w[a + ".attention.decay.A_log"] = (rnd(h) - 2).bfloat16()
                w[a + ".attention.decay.dt_bias"] = rnd(h).bfloat16()
            else:
                w[a + ".attention.indexer.q_input_norm.bias"] = (0.1 * rnd(d)).bfloat16()
                w[a + ".attention.indexer.k_norm.bias"] = (0.1 * rnd(S["*"]["indexer.wk"][0])).bfloat16()
            continue
        f = f"layers.{i - 1}" if c == "E" else f"layers.{i}"  # a MoE is stored under its mixer's number
        put(f + ".ffn_norm", (d,))
        streams(f + ".ffn_connection")
        for n, s in S[c].items():
            put(f"{f}.{n}", s)
        if c == "E":
            w[f + ".shortcut_moe_reader.read_logit"] = rnd(3).bfloat16()
            w[f + ".router_biases"] = 0.05 * rnd(p["moe"]["num_experts"])
            for e in range(p["moe"]["num_experts"]):
                for n in ("w1", "w2"):
                    w[f"{f}.experts.{e}.{n}.weight"], w[f"{f}.experts.{e}.{n}.weight_scale"] = pack(rnd(*S[n]) * S[n][1] ** -0.5)
    for n in [
        n
        for n in w
        if n.endswith(
            (
                ".attention.wq.weight",
                ".attention.wk.weight",
                ".attention.wv.weight",
                ".attention.wo.weight",
                ".shared_experts.w1.weight",
                ".shared_experts.w2.weight",
                ".ffn.w1.weight",
                ".ffn.w2.weight",
            )
        )
    ]:
        i = int(n.split(".")[1])
        if ".attention." in n and p["hybrid_layer_pattern"][i] == "M":
            continue
        x = w[n].float()
        w[n.replace(".weight", ".qscale_weight")] = NC.pow2(torch.ceil(torch.log2(x.unflatten(-1, (-1, 32)).abs().amax(-1) / 448)))
    return w


def write(out, params=REAL, tekken=None, seed=0, **kw):
    from safetensors.torch import save_file

    os.makedirs(out, exist_ok=True)
    p = tiny_params(params, **kw)
    w = {k: v.contiguous() for k, v in tiny_weights(p, seed).items()}
    json.dump(p, open(os.path.join(out, "params.json"), "w"), indent=1)
    save_file(w, os.path.join(out, "consolidated-00001-of-00001.safetensors"))
    json.dump(
        {"metadata": {}, "weight_map": dict.fromkeys(w, "consolidated-00001-of-00001.safetensors")},
        open(os.path.join(out, "consolidated.safetensors.index.json"), "w"),
    )
    t = copy.deepcopy(tekken) if tekken else tiny_tokenizer()
    n = p["vocab_size"]
    t["config"].update(num_vocab_tokens=n, default_vocab_size=n)
    t["vocab"] = t["vocab"][: n - t["config"]["default_num_special_tokens"]]
    json.dump(t, open(os.path.join(out, "tekken.json"), "w"))
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tekken")
    a = ap.parse_args()
    write(a.out, tekken=json.load(open(a.tekken)) if a.tekken else None)
    print("tiny NemoChonk in", a.out)
