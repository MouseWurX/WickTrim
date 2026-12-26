#!/usr/bin/env python3
"""NVIDIA's Dory2.0 (model_type "dory2") in PyTorch, for the measuring step (hess_hf.py).

Transformers has no class for this model yet. This one follows the graph in NVIDIA's llama.cpp branch
(src/models/dory2.cpp, MIT, github.com/ggml-org/llama.cpp pull request 32766) and reads the weights under their own names.

The model is 14 input layers, 24 looped layers and 14 output layers. The looped ones run 1 to 4 times for each word with the
same weights, so a hook on one of their weights fires once a loop and hess_hf.py sums every loop. Set the number with
WICKTRIM_LOOPS (default: the model's own config, 4).

Attention has no position encoding. A gated delta product (GDP) layer reads m Householder steps for each word:
    S <- exp(g) S,   d = b (v - S^T k),   S <- S + k d^T,   out = S^T q / sqrt(size of k)
gdp() solves these in blocks instead of one step at a time: inside a block the steps are one triangular system.
"""

import json, math, os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

BLOCK = 192  # Householder steps solved together


def is_native(path):
    try:
        return json.load(open(os.path.join(path, "config.json"))).get("model_type") == "dory2"
    except (OSError, ValueError, AttributeError):
        return False


def gdp(q, k, v, g, b, block=BLOCK):
    """q [B,H,T,K]; k [B,H,T*m,K]; v [B,H,T*m,V]; g, b [B,H,T*m] (g is a log decay) -> [B,H,T,V], read after each word's last step"""
    B, H, N, K = k.shape
    T = q.shape[2]
    m = N // T
    block = max(m, block // m * m)
    S = v.new_zeros(B, H, K, v.shape[-1])
    outs = []
    for i in range(0, N, block):
        kk, vv, bb = k[:, :, i : i + block], v[:, :, i : i + block], b[:, :, i : i + block, None]
        G = g[:, :, i : i + block].cumsum(-1)
        n = kk.shape[2]
        decay = torch.exp((G[..., :, None] - G[..., None, :]).clamp(max=0))  # from step s to step t >= s
        A = (bb * (kk @ kk.transpose(-1, -2)) * decay).tril(-1) + torch.eye(n, dtype=k.dtype, device=k.device)
        first = torch.exp(G)[..., None]  # what is left of the state that came in
        d = torch.linalg.solve_triangular(A, bb * (vv - first * (kk @ S)), upper=False, unitriangular=True)
        at = torch.arange(m - 1, n, m, device=k.device)
        qq = q[:, :, i // m : (i + n) // m]
        reads = ((qq @ kk.transpose(-1, -2)) * decay[:, :, at]).tril(m - 1) if m == 1 else (qq @ kk.transpose(-1, -2)) * (
            decay[:, :, at] * (torch.arange(n, device=k.device)[None] <= at[:, None])
        )
        outs.append(first[:, :, at] * (qq @ S) + reads @ d)
        S = first[:, :, -1:] * S + (kk * decay[:, :, -1, :, None]).transpose(-1, -2) @ d
    return torch.cat(outs, 2) / math.sqrt(K)


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def unit(x):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


def lin(i, o, bias=False):
    return nn.Linear(i, o, bias=bias)


class Norm(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(n)), eps

    def forward(self, x):
        return (rms(x.float(), self.eps) * self.weight.float()).to(x.dtype)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj, self.down_proj = lin(c.hidden_size, c.intermediate_size), lin(c.intermediate_size, c.hidden_size)

    def forward(self, x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, d = c.hidden_size, c.head_dim
        self.d, self.nk = d, c.num_key_value_heads
        self.rep = c.num_attention_heads // self.nk
        self.q_proj, self.k_proj = lin(D, c.num_attention_heads * d), lin(D, self.nk * d)
        self.v_proj, self.o_proj = lin(D, self.nk * d), lin(c.num_attention_heads * d, D)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (p(x).view(B, T, -1, self.d).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        k, v = (t.repeat_interleave(self.rep, 1) for t in (k, v))
        return self.o_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1))


class GDP(nn.Module):
    def __init__(self, c):
        super().__init__()
        D = c.hidden_size
        self.m, self.hv, self.sv = c.linear_num_householder, c.linear_num_value_heads, c.linear_value_head_dim
        self.hk, self.sk, self.eps = c.linear_num_key_heads, c.linear_key_head_dim, c.rms_norm_eps
        vd, kd, m = self.hv * self.sv, self.hk * self.sk, self.m
        self.q_proj, self.k_proj, self.v_proj = lin(D, kd), lin(D, m * kd), lin(D, m * vd)
        self.z_proj, self.a_proj, self.b_proj = lin(D, vd), lin(D, self.hv), lin(D, m * self.hv)
        self.out_proj = lin(vd, D)
        ch, kernel = m * vd + (m + 1) * kd, c.linear_conv_kernel_dim
        self.conv1d = nn.Conv1d(ch, ch, kernel, groups=ch, padding=kernel - 1, bias=False)
        self.A_log, self.dt_bias = nn.Parameter(torch.zeros(self.hv)), nn.Parameter(torch.zeros(self.hv))
        self.norm = Norm(vd, c.rms_norm_eps)

    def forward(self, x):
        B, T, _ = x.shape
        m, hv, sv, hk, sk = self.m, self.hv, self.sv, self.hk, self.sk
        mixed = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], -1).transpose(1, 2)
        mixed = F.silu(self.conv1d(mixed)[..., :T]).transpose(1, 2).float()
        v, k, q = mixed.split([m * hv * sv, m * hk * sk, hk * sk], -1)
        v = v.reshape(B, T * m, hv, sv).transpose(1, 2)
        k = unit(k.reshape(B, T * m, hk, sk)).transpose(1, 2).repeat_interleave(hv // hk, 1)
        q = unit(q.reshape(B, T, hk, sk)).transpose(1, 2).repeat_interleave(hv // hk, 1)
        g = -F.softplus(self.a_proj(x).float() + self.dt_bias.float()) * torch.exp(self.A_log.float())
        g = F.pad(g[:, :, None], (0, 0, 0, m - 1)).reshape(B, T * m, hv).transpose(1, 2)  # only a word's first step decays
        b = torch.sigmoid(self.b_proj(x).float()).reshape(B, T * m, hv).transpose(1, 2)
        # the solver's own tables are about 2 GB a layer at 2048 words, so a backward pass makes them again instead of keeping them.
        # No weight sits inside it: nothing hess_hf.py counts runs twice
        o = checkpoint(gdp, q, k, v, g, b, use_reentrant=False) if torch.is_grad_enabled() else gdp(q, k, v, g, b)
        o = o.transpose(1, 2).reshape(B, T, -1) * F.silu(self.z_proj(x).float())
        o = rms(o.reshape(B, T, hk, -1), self.eps).reshape(B, T, -1) * self.norm.weight.float()
        return self.out_proj(o.to(x.dtype))


class LoopConditioning(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, C, R = c.hidden_size, c.loop_conditioning_hidden_size, c.loop_adapter_rank
        self.gamma_head, self.beta_head, self.gate_head = lin(C, D, True), lin(C, D, True), lin(C, D, True)
        self.adapter_gate, self.up_proj, self.down_proj = lin(C, R, True), lin(R, D), lin(D, R)


class Layer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.norm = Norm(c.hidden_size, c.rms_norm_eps)
        self.mixer = {"mlp": MLP, "full_attention": Attention, "linear_attention": GDP}[c.layer_types[i]](c)
        if i >= c.n_input_layers:
            self.loop_conditioning = LoopConditioning(c)

    def forward(self, x, c=None):
        y = self.norm(x)
        if c is None:
            return x + self.mixer(y)
        L = self.loop_conditioning
        y = y * (1 + L.gamma_head(c)) + L.beta_head(c)
        y = y + L.up_proj(L.down_proj(y) * L.adapter_gate(c))
        return x + self.mixer(y) * (1 + L.gate_head(c))


class Inner(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, C = c.hidden_size, c.loop_conditioning_hidden_size
        self.embed_tokens = nn.Embedding(c.vocab_size, D)
        self.layers = nn.ModuleList(Layer(c, i) for i in range(c.num_hidden_layers))
        self.norm_f = Norm(D, c.rms_norm_eps)
        self.loop_conditioner = nn.Module()
        self.loop_conditioner.mlp = nn.Sequential(lin(2 * C, C, True), nn.SiLU(), lin(C, C, True))
        self.loop_seam = nn.Module()
        for n in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
            setattr(self.loop_seam, n, lin(C, D, True))
        self.loop_seam.entry_norm = Norm(D, c.rms_norm_eps)
        self.state_update = nn.Module()
        self.state_update.proj = lin(D, D, True)
        self.state_update.base_alpha_raw = nn.Parameter(torch.zeros(D))


class Dory2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config, self.model = c, Inner(c)
        self.lm_head = lin(c.hidden_size, c.vocab_size)
        self.loops = int(os.environ.get("WICKTRIM_LOOPS") or c.n_recurrent_loops)
        if not 1 <= self.loops <= c.loop_conditioning_max_loops:
            raise SystemExit(f"dory2: {self.loops} loops, the model takes 1 to {c.loop_conditioning_max_loops}")

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def condition(self, progress, budget):
        w = self.model.loop_conditioner.mlp[0].weight
        half = w.shape[0] // 2
        f = 100 * torch.exp(torch.arange(half, device=w.device).float() * (-math.log(100.0) / half))
        parts = [fn(f * t) for t in (progress, budget) for fn in (torch.cos, torch.sin)]
        return self.model.loop_conditioner.mlp(torch.cat(parts).to(w.dtype))

    def forward(self, input_ids=None, inputs_embeds=None, **_):
        c, M, n = self.config, self.model, self.loops
        a, z = c.n_input_layers, c.n_input_layers + c.n_recurrent_layers
        x = M.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        for L in M.layers[:a]:
            x = L(x)
        first = state = x
        seam, alpha = M.loop_seam, F.softplus(M.state_update.base_alpha_raw.float()).to(x.dtype)
        for i in range(n):
            cond = self.condition((i + 1) / n, n / c.loop_conditioning_max_loops)
            if torch.is_grad_enabled() and not cond.requires_grad:
                cond.requires_grad_()  # a backward hook only fires on a layer whose input has a gradient
            x = start = state + first
            if i:
                x = seam.entry_norm(x) * (1 + seam.entry_gamma(cond)) + seam.entry_beta(cond)
                if c.loop_input_mixing:
                    x = x + first * seam.input_mix(cond)
            for L in M.layers[a:z]:
                x = L(x, cond)
            new = state + torch.sigmoid(M.state_update.proj(start)) * alpha * (x - state)
            state = state + (new - state) * (seam.exit_gate(cond) + (0 if i else 1))
        x = state
        for L in M.layers[z:]:
            x = L(x, cond)
        return SimpleNamespace(logits=self.lm_head(M.norm_f(x)))


def tokenizer(path):
    """AutoTokenizer reads config.json first, and Transformers refuses this model's layer names. The tokenizer file needs neither.
    The chat template is a file of its own: without it, texts would be read outside the model's turn and tool calls in a foreign format"""
    from transformers import PreTrainedTokenizerFast

    with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
        c = json.load(f)
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(path, "tokenizer.json"), **{k: c[k] for k in ("bos_token", "eos_token", "unk_token", "pad_token") if c.get(k)})
    own = os.path.join(path, "chat_template.jinja")
    if os.path.isfile(own):
        with open(own, encoding="utf-8") as f:
            tok.chat_template = f.read()
    else:
        tok.chat_template = c.get("chat_template")
    if not tok.chat_template:
        raise SystemExit(f"dory2: no chat template in {path} (chat_template.jinja)")
    return tok


def load(path, dev="cpu", dtype=None):
    """the model with every weight filled from the folder's safetensors files, or a stop"""
    from safetensors import safe_open

    c = SimpleNamespace(**json.load(open(os.path.join(path, "config.json"))))
    if c.hidden_act != "relu2" or c.tie_word_embeddings:
        raise SystemExit("dory2: this class knows only the relu2 model with its own output layer")
    dtype = dtype or torch.bfloat16
    with torch.device("meta"):
        m = Dory2(c)
    want, have = set(m.state_dict()), {}
    for f in sorted(x for x in os.listdir(path) if x.endswith(".safetensors")):
        with safe_open(os.path.join(path, f), "pt") as s:
            for k in s.keys():
                have[k] = s.get_tensor(k).to(device=dev, dtype=dtype)
    if set(have) != want:
        raise SystemExit(f"dory2: weights differ: missing {sorted(want - set(have))[:4]}, unknown {sorted(set(have) - want)[:4]}")
    m.load_state_dict(have, assign=True)
    return m.eval()
