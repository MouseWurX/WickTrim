"""The numbers behind the rounding, for what stands outside the layers and for a model that loops over some of them. A made-up Dory2 of a few MB."""

import os, re, subprocess, sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
tokenizers = pytest.importorskip("tokenizers")
gguf = pytest.importorskip("gguf")
import numpy as np  # noqa: E402

from test_dory2 import dory2, folder  # noqa: E402, F401

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "src", "wicktrim", "scripts")
sys.path.insert(0, SCRIPTS)
import hess_hf  # noqa: E402
import iq_round  # noqa: E402

NAMES = {"lm_head": "output.weight", "model.state_update.proj": "loop.state.weight", "model.loop_conditioner.mlp.0": "loop.cond.weight"}


def gguf_of(name):
    """our own names: hess_hf.py finds a weight by its values"""
    m = re.match(r"model\.layers\.(\d+)\.(.+)$", name)
    return f"blk.{m[1]}.{m[2]}.weight" if m else NAMES.get(name)


@pytest.fixture
def made(folder, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WICKTRIM_LOOPS", "2")
    words = {f"w{i}": i for i in range(64)}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token="w0"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    t.save(os.path.join(folder, "tokenizer.json"))
    for n, x in (("tokenizer_config.json", '{"unk_token": "w0"}'), ("chat_template.jinja", "{{ messages }}")):
        with open(os.path.join(folder, n), "w", encoding="utf-8") as f:
            f.write(x)
    r = np.random.default_rng(0)
    text = os.path.join(folder, "read.txt")
    with open(text, "w", encoding="utf-8") as f:
        f.write(" ".join(f"w{i}" for i in r.integers(0, 64, 32 * 12)))
    m = dory2.load(folder, dtype=torch.float32).requires_grad_(False)
    ref = os.path.join(folder, "ref.gguf")
    w = gguf.GGUFWriter(ref, "dory2")
    for n, x in m.named_modules():
        if isinstance(x, torch.nn.Linear) and gguf_of(n):
            w.add_tensor(gguf_of(n), x.weight.numpy())
    w.add_tensor("token_embd.weight", m.model.embed_tokens.weight.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return folder, m, text, ref


def sums(made, out, *more, room=None):
    d, _, text, ref = made
    code = "import sys, hess_hf\n" + (f"real = hess_hf.in_passes\nhess_hf.in_passes = lambda s, r: real(s, {{k: {room} for k in r}})\n" if room else "") + "hess_hf.main()"
    p = subprocess.run([sys.executable, "-c", code, "--model", d, "--text", text, "--out", os.path.join(d, out), "--chunks", "12", "--ctx", "32", "--match-gguf", ref, *more],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": SCRIPTS})
    return p, {f[:-3]: torch.load(os.path.join(d, out, f)) for f in os.listdir(os.path.join(d, out)) if f.endswith(".pt")} if p.returncode == 0 else {}


def test_the_output_layer_and_the_loops_own_matrices_get_their_sums(made):
    d, m, text, _ = made
    p, got = sums(made, "hess", "--no-out")
    assert p.returncode == 0, p.stdout + p.stderr
    assert {"output.weight", "loop.state.weight", "loop.cond.weight"} <= set(got) and "token_embd.weight" not in got
    # beside the same sums taken by hand
    seen = {}
    for n in NAMES:
        m.get_submodule(n).register_forward_pre_hook(lambda mod, a, n=n: seen.setdefault(n, []).append(a[0].detach().reshape(-1, a[0].shape[-1])))
    ids = torch.tensor([int(x[1:]) for x in open(text, encoding="utf-8").read().split()]).reshape(12, 32)
    with torch.no_grad():
        for x in ids:
            m(x[None])
    for n, g in NAMES.items():
        x = torch.cat(seen[n])
        assert torch.allclose(got[g]["H_in"], x.T @ x / len(x), rtol=1e-3, atol=1e-5), g
    # how much each has really read: every word, every word in each of two loops, and the loop's own number, which is the same in every chunk
    assert [got[NAMES[n]]["n"] for n in NAMES] == [384, 768, 2]


@pytest.mark.parametrize("side", [["--no-out"], []])
def test_several_passes_give_the_sums_of_one(made, side):
    a, one = sums(made, "one", *side)
    b, more = sums(made, "more", *side, room=2e-5)
    assert a.returncode == b.returncode == 0, a.stderr + b.stderr
    assert "passes of the text for them" in b.stdout and "passes of the text for them" not in a.stdout
    assert set(one) == set(more)
    for k in one:
        assert one[k].keys() == more[k].keys() and one[k]["n"] == more[k]["n"]
        assert all(torch.equal(one[k][x], more[k][x]) for x in ("H_in", "H_out") if x in one[k]), k
    assert "H_out" not in one["output.weight"]


def test_a_few_layers_alone_get_every_loops_output_side(made):
    _, whole = sums(made, "whole")
    p, few = sums(made, "few", "--only", r"^blk\.3\.")
    assert p.returncode == 0 and "backward from layer 3 on" in p.stdout and len(few) > 3
    for k in few:
        assert torch.allclose(few[k]["H_out"], whole[k]["H_out"], rtol=1e-3, atol=1e-6), k


def test_by_layer_refuses_a_model_that_loops(made):
    p, _ = sums(made, "by", "--no-out", "--by-layer", "4")
    assert p.returncode and "runs layer 2 more than once" in p.stderr


def test_passes_hold_what_fits():
    s = {"a": ("x", 3), "b": ("x", 3), "c": ("y", 9), "d": ("x", 1), "e": ("x", 1)}
    assert hess_hf.in_passes(s, {"x": 6, "y": 5}) == [["a", "b", "c"], ["d", "e"]]
    assert hess_hf.in_passes({}, {}) == [[]]


def test_a_tall_matrix_is_rounded_a_piece_at_a_time(monkeypatch):
    """rows don't hang on each other: the pieces come out as the whole does"""
    r = np.random.default_rng(0)
    W = torch.from_numpy(r.normal(size=(1, 96, 64)).astype(np.float32))
    x = torch.from_numpy((r.normal(size=(256, 64)) @ r.normal(size=(64, 64))).astype(np.float32))
    H = (x.T @ x / 256)[None]
    raw = gguf.quants.quantize(W[0].numpy(), gguf.GGMLQuantizationType.Q5_0).reshape(-1, 22)
    whole, _, _ = iq_round.improve("Q5_0", raw, W, H, tol=0, sweeps=2)
    parts = [iq_round.improve("Q5_0", raw[2 * i : 2 * i + 64], W[:, i : i + 32], H, tol=0, sweeps=2)[0] for i in (0, 32, 64)]
    assert np.array_equal(whole, np.concatenate(parts))


def test_shares_go_by_time():
    # as many numbers, but the wide one takes a step for each of its columns
    assert iq_round.work([4096, 1024]) == 3 * iq_round.work([1024, 4096]) and iq_round.work([64, 64, 8]) == 8 * iq_round.work([64, 64])
