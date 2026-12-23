"""NemoChonk's PyTorch class, on a made-up model of a few MB. Needs PyTorch and the pinned transformers (see nemochonk.py), else
it is skipped. Nothing is downloaded. It proves that the code runs and that the sums are right, not how the real model behaves."""

import json
import os
import subprocess
import sys
import types

import pytest

from wicktrim import core

torch = pytest.importorskip("torch")
if not hasattr(pytest.importorskip("transformers"), "Mistral5NemochonkForCausalLM"):
    pytest.skip("this transformers has no NemoChonk", allow_module_level=True)
sys.path.insert(0, core.FOLDER)
import nemochonk as nc  # noqa: E402
import nemochonk_mjf as mjf  # noqa: E402
import nemochonk_tiny as tiny  # noqa: E402

F = torch.nn.functional


def off(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp(min=1e-30))


def in_grad(m, ids):
    """the answers, and the gradient at the words going in"""
    e = m.model.embed_tokens(ids).detach().requires_grad_(True)
    y = m(inputs_embeds=e, use_cache=False).logits
    F.cross_entropy(y[0, :-1], ids[0, 1:]).backward()
    return y.detach(), e.grad


def one_by_one(self, x, idx, w):
    """the experts in a plain loop, keeping each one's output gradients"""
    out = torch.zeros_like(x)
    self.seen = {}
    for e in idx.unique().tolist():
        t, p = torch.where(idx == e)
        up = F.linear(x[t], self.up_proj[e])
        down = F.linear(self.act_fn(up), self.down_proj[e])
        for part, y in (("up", up), ("down", down)):
            y.register_hook(lambda g, k=(part, e): self.seen.setdefault(k, []).append(g.detach()))
        out = out.index_add(0, t, down * w[t, p, None])
    return out


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("nemochonk"))
    tiny.write(d)
    return d


@pytest.fixture(scope="module")
def model(folder):
    m = nc.load(folder, "cpu", log=lambda *a, **k: None)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture(scope="module")
def ids():
    return torch.randint(1000, 2048, (1, 160), generator=torch.Generator().manual_seed(1))


def layers(m):
    return [x.mlp.experts for x in m.model.layers if hasattr(x.mlp, "experts")]


def test_4_bit_values_survive_unpacking_and_packing():
    g = torch.Generator().manual_seed(0)
    data = torch.randint(0, 256, (48, 16), dtype=torch.uint8, generator=g)
    scale = torch.randint(100, 150, (48, 1), dtype=torch.uint8, generator=g)
    w = nc.unpack(data, scale, torch.float32)
    assert torch.equal(nc.unpack(*tiny.pack(w), torch.float32), w)


def test_packed_experts_are_the_same_model_as_unpacked_ones(folder, model, ids):
    full = nc.load(folder, "cpu", experts="full", log=lambda *a, **k: None)
    for p in full.parameters():
        p.requires_grad_(False)
    (a, ga), (b, gb) = in_grad(model, ids), in_grad(full, ids)
    assert off(a, b) < 1e-5 and off(ga, gb) < 1e-5


def test_the_grouped_experts_and_the_measuring_match_a_plain_loop(model, ids, monkeypatch):
    a, ga = in_grad(model, ids)
    experts = layers(model)
    with monkeypatch.context() as mp:
        for ex in experts:
            mp.setattr(ex, "forward", types.MethodType(one_by_one, ex))
        c, gc = in_grad(model, ids)
    assert off(a, c) < 1e-5 and off(ga, gc) < 1e-5
    for ex in experts:
        ex.tap = mjf.Sums(ex)
    in_grad(model, ids)
    for ex in experts:
        for part, (total, count) in ex.tap.part.items():
            for e in range(ex.num_experts):
                g = torch.cat(ex.seen.get((part, e), [torch.zeros(0, total.shape[1])])).double()
                assert int(count[e]) == len(g)
                assert torch.allclose(total[e], g.square().sum(0), rtol=1e-3, atol=1e-12)
        ex.tap = None
        del ex.seen
    monkeypatch.setattr(nc, "CHUNK_BYTES", 3 * experts[0].up_proj[0].numel() * 4)  # three experts at a time
    d, gd = in_grad(model, ids)
    assert off(a, d) < 1e-5 and off(ga, gd) < 1e-5


def test_later_words_do_not_change_earlier_answers(model, ids):
    other = ids.clone()
    other[0, 100:] = 1500
    with torch.no_grad():
        a, b = (model(input_ids=x, use_cache=False).logits[0, :100] for x in (ids, other))
    assert off(a, b) < 1e-5


def test_a_tensor_that_is_missing_or_unknown_stops_the_load(folder):
    with open(os.path.join(folder, "params.json"), encoding="utf-8") as f:
        params = json.load(f)
    names = list(nc.Files(folder).at)
    nc.check_names(nc.tensor_map(params), names)
    for wrong in ([n for n in names if n != "norm.weight"], [*names, "layers.0.surprise.weight"]):
        with pytest.raises(ValueError):
            nc.check_names(nc.tensor_map(params), wrong)


def test_the_measuring_step_from_the_command_line(folder, tmp_path):
    gguf = pytest.importorskip("gguf")
    pytest.importorskip("mistral_common")
    text, spans, out = (str(tmp_path / n) for n in ("t.txt", "t.spans.json", "mjf.gguf"))
    words = "the rain in the north and the sea in the east 12 34. " * 60
    with open(text, "w", encoding="utf-8") as f:
        f.write(words)
    with open(spans, "w", encoding="utf-8") as f:
        json.dump({"spans": [[0, len(words) // 2, 1.0], [len(words) // 2, len(words), 0.0]]}, f)
    cmd = [sys.executable, os.path.join(core.FOLDER, "nemochonk_mjf.py"), "--model", folder, "--text", text, "--out", out]
    p = subprocess.run([*cmd, "--spans", spans, "--chunks", "2", "--ctx", "256"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    names = {t.name for t in gguf.GGUFReader(out).tensors}
    assert len(names) == 4 * 4 and any(n.endswith("ffn_up_exps.weight.out_sum2") for n in names)
