"""The Dory2 class, on a made-up model of a few MB: no download and no card."""

import json, math, os, sys

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "wicktrim", "scripts"))
import dory2  # noqa: E402

CONFIG = dict(
    model_type="dory2", vocab_size=64, hidden_size=32, tie_word_embeddings=False, rms_norm_eps=1e-5, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, hidden_act="relu2",
    linear_num_value_heads=4, linear_value_head_dim=8, linear_num_key_heads=2, linear_key_head_dim=8,
    linear_conv_kernel_dim=4, linear_num_householder=3, n_input_layers=1, n_recurrent_layers=3, n_output_layers=2,
    n_recurrent_loops=4, loop_conditioning_hidden_size=8, loop_conditioning_max_loops=4, loop_adapter_rank=8,
    loop_input_mixing=True,
    layer_types=["linear_attention", "mlp", "full_attention", "linear_attention", "mlp", "linear_attention"],
)  # fmt: skip


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.delenv("WICKTRIM_LOOPS", raising=False)
    torch.manual_seed(0)
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    m = dory2.Dory2(dory2.SimpleNamespace(**CONFIG))
    st.save_file({k: v.clone() for k, v in m.state_dict().items()}, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


@pytest.mark.parametrize("m,words", [(3, 50), (1, 40), (2, 37)])
def test_blocks_match_one_step_at_a_time(m, words):
    torch.manual_seed(1)
    t = dict(dtype=torch.float64)
    n, K = words * m, 8
    q, k = dory2.unit(torch.randn(2, 4, words, K, **t)), dory2.unit(torch.randn(2, 4, n, K, **t))
    v, b, g = torch.randn(2, 4, n, 5, **t), torch.rand(2, 4, n, **t), -torch.rand(2, 4, n, **t) * 0.3
    S, out = torch.zeros(2, 4, K, 5, **t), []
    for i in range(n):
        S = S * torch.exp(g[:, :, i, None, None])
        d = b[:, :, i, None] * (v[:, :, i] - (k[:, :, i, None] @ S)[:, :, 0])
        S = S + k[:, :, i, :, None] * d[:, :, None]
        if i % m == m - 1:
            out.append((q[:, :, i // m, None] @ S)[:, :, 0] / math.sqrt(K))
    assert (torch.stack(out, 2) - dory2.gdp(q, k, v, g, b, 24)).abs().max() < 1e-12


def test_every_loop_reaches_a_looped_weight(folder, monkeypatch):
    x = torch.randint(0, 64, (1, 20))
    for loops in (1, 2, 4):
        monkeypatch.setenv("WICKTRIM_LOOPS", str(loops))
        m, seen = dory2.load(folder, dtype=torch.float32), {0: 0, 3: 0, 5: 0}
        for i in seen:
            m.model.layers[i].mixer.out_proj.register_forward_hook(lambda *_, i=i: seen.__setitem__(i, seen[i] + 1))
        m(x)
        assert seen == {0: 1, 3: loops, 5: 1}


def test_every_layer_weight_gets_an_output_side(folder):
    """hess_hf.py reads the output side with backward hooks; a weight whose hook stays silent would be planned without a price"""
    m, seen = dory2.load(folder, dtype=torch.float32), {}
    [p.requires_grad_(False) for p in m.parameters()]
    lin = {n: x for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and ".layers." in n}
    for n, x in lin.items():
        x.register_full_backward_hook(lambda mod, gi, go, n=n: seen.__setitem__(n, seen.get(n, 0) + 1))
    e = m.get_input_embeddings()(torch.randint(0, 64, (1, 12))).requires_grad_()
    m(inputs_embeds=e).logits.logsumexp(-1).sum().backward()
    assert seen == {n: 4 if ".layers.0." not in n and int(n.split(".")[2]) < 4 else 1 for n in lin}


def test_recomputing_the_solver_changes_no_gradient(folder, monkeypatch):
    m, out = dory2.load(folder, dtype=torch.float32), []
    x = torch.randint(0, 64, (1, 16))
    for ck in (dory2.checkpoint, lambda f, *a, use_reentrant: f(*a)):
        monkeypatch.setattr(dory2, "checkpoint", ck)
        e = m.get_input_embeddings()(x).detach().requires_grad_()
        m(inputs_embeds=e).logits.logsumexp(-1).sum().backward()
        out.append(e.grad)
    assert torch.allclose(*out)


def test_keeping_the_working_values_off_the_card_changes_no_gradient(folder):
    import hess_hf

    m, out, x = dory2.load(folder, dtype=torch.float32), [], torch.randint(0, 64, (1, 16))
    [p.requires_grad_(False) for p in m.parameters()]
    for kind in ("cuda", "cpu"):  # no card here: the first keeps everything in place, the second moves it all
        e = m.get_input_embeddings()(x).detach().requires_grad_()
        with hess_hf.off_card(m, kind):
            y = m(inputs_embeds=e).logits
        y.logsumexp(-1).sum().backward()
        out.append(e.grad)
    assert torch.equal(*out)


def test_a_word_never_sees_a_later_one(folder):
    m = dory2.load(folder, dtype=torch.float32)
    x = torch.randint(0, 64, (1, 30))
    y = x.clone()
    y[0, 20:] = (y[0, 20:] + 1) % 64
    a, b = m(x).logits, m(y).logits
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5) and not torch.allclose(a[:, 20:], b[:, 20:], atol=1e-3)


def test_stops_on_a_missing_weight_or_a_wrong_loop_count(folder, monkeypatch):
    p = os.path.join(folder, "model.safetensors")
    w = st.load_file(p)
    monkeypatch.setenv("WICKTRIM_LOOPS", "5")
    with pytest.raises(SystemExit, match="1 to 4"):
        dory2.load(folder)
    monkeypatch.delenv("WICKTRIM_LOOPS")
    w.pop("lm_head.weight")
    st.save_file(w, p)
    with pytest.raises(SystemExit, match="lm_head"):
        dory2.load(folder)


def test_the_tokenizer_brings_the_models_own_chat_template(folder):
    tokenizers = pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    words = {"<unk>": 0, "<s>": 1, "<|im_end|>": 2, "hello": 3}
    tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token="<unk>")).save(os.path.join(folder, "tokenizer.json"))
    with open(os.path.join(folder, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump({"bos_token": "<s>", "eos_token": "<|im_end|>", "unk_token": "<unk>"}, f)
    with pytest.raises(SystemExit, match="no chat template"):
        dory2.tokenizer(folder)
    with open(os.path.join(folder, "chat_template.jinja"), "w", encoding="utf-8") as f:
        f.write("{% for m in messages %}[{{ m.role }}] {{ m.content }}{% endfor %}")
    tok = dory2.tokenizer(folder)
    assert tok.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False) == "[user] hello"
    assert (tok.bos_token, tok.eos_token) == ("<s>", "<|im_end|>")
