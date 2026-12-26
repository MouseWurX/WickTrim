"""rival_gguf.py (read a finished GGUF a matrix at a time, from disk or a link) and write_gguf.py (write one from finished matrices).

The GGUF here is built by hand from the format's description, not by the scripts under test. The check against llama-quantize
itself needs llama.cpp and is described in scripts/README.md."""

import io
import os
import struct
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src", "wicktrim", "scripts"))
import rival_gguf as rg  # noqa: E402
import write_gguf as wg  # noqa: E402


def _text(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _gguf(path, settings, tensors, align=32):
    """settings: [(key, kind, value)] (4 = uint32, 8 = text); tensors: [(name, shape, type number, bytes)]"""
    kv = b""
    for k, kind, v in settings:
        kv += _text(k) + struct.pack("<I", kind) + (_text(v) if kind == 8 else struct.pack("<I", v))
    index, off, body = b"", 0, b""
    for name, shape, kind, data in tensors:
        index += _text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, off)
        body += data + b"\0" * (-len(data) % align)
        off = len(body)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(settings)) + kv + index
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % align) + body)


def _q8_0(x):
    """rows of 32 weights: a half-precision scale and 32 signed bytes, as ggml writes Q8_0"""
    out = []
    for row in x.reshape(-1, 32):
        d = np.abs(row).max() / 127
        q = np.rint(row / d if d else row * 0).astype(np.int8)
        out.append(np.float16(d).tobytes() + q.tobytes())
    return np.frombuffer(b"".join(out), np.uint8).reshape(x.shape[0], -1)


@pytest.fixture
def model(tmp_path):
    r = np.random.default_rng(1)
    w = {
        "token_embd.weight": r.normal(size=(4, 64)).astype(np.float32),
        "blk.10.ffn_up.weight": r.normal(size=(2, 32)).astype(np.float32),
        "blk.2.ffn_up.weight": r.normal(size=(2, 32)).astype(np.float32),
        "output_norm.weight": r.normal(size=64).astype(np.float32),
    }
    path = str(tmp_path / "model-F32.gguf")
    settings = [("general.architecture", 8, "test"), ("general.name", 8, "Test"), ("general.file_type", 4, 0)]
    _gguf(path, settings, [(n, list(reversed(a.shape)), 0, a.tobytes()) for n, a in w.items()])
    return path, w


def test_reads_settings_matrices_and_values(model):
    path, w = model
    g = rg.Gguf(path)
    assert g.settings["general.architecture"] == "test" and g.settings["general.file_type"] == 0
    assert list(g.tensors) == list(w)  # the file's own order
    t = g.tensors["token_embd.weight"]
    assert (t.type, t.shape, t.bytes) == ("F32", (64, 4), 64 * 4 * 4)
    for n, a in w.items():
        assert g.raw(n).tobytes() == a.tobytes()
    assert np.frombuffer(g.rows("token_embd.weight", 1, 2).tobytes(), np.float32).tolist() == w["token_embd.weight"][1:3].ravel().tolist()


def test_type_sizes_match_ggml():
    # (weights in a block, bytes in a block) from ggml-common.h of llama.cpp d5805a31
    known = {"Q8_0": (32, 34), "IQ1_M": (256, 56), "IQ1_S": (256, 50), "IQ3_XXS": (256, 98), "Q2_0": (64, 18), "PTQ1_0": (128, 28),
             "Q1_0": (128, 18), "NVFP4": (64, 36), "F8_E4M3": (1, 1), "MXFP4": (32, 17), "TQ1_0": (256, 54)}  # fmt: skip
    for k, v in known.items():
        assert rg.TYPES[k][1:] == v, k
    assert rg.row_bytes("Q8_0", 64) == 68
    with pytest.raises(ValueError):
        rg.row_bytes("Q4_K", 96)


class _Answer(io.BytesIO):
    def __init__(self, b, at, size):
        super().__init__(b)
        self.status, self.headers = 206, {"Content-Range": f"bytes {at}-{at + len(b) - 1}/{size}"}

    def geturl(self):
        return "https://cdn.example/model"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_reads_a_link_by_ranges_like_the_disk(model, monkeypatch):
    path, w = model
    data = open(path, "rb").read()
    asked = []

    def opener(req, timeout=None):
        a, b = map(int, req.headers["Range"].removeprefix("bytes=").split("-"))
        asked.append(req.full_url)
        return _Answer(data[a : b + 1], a, len(data))

    real = rg.Web.__init__
    monkeypatch.setattr(rg.Web, "__init__", lambda self, link, **k: real(self, link, open_=opener, sleep=lambda s: None))
    g = rg.Gguf("https://huggingface.co/x/y/resolve/0123abcd/model-F32.gguf")
    assert list(g.tensors) == list(w)
    assert g.raw("blk.2.ffn_up.weight").tobytes() == w["blk.2.ffn_up.weight"].tobytes()
    assert asked[0].startswith("https://huggingface.co/") and set(asked[1:]) == {"https://cdn.example/model"}  # the link followed once


def test_writes_in_llama_quantize_order_with_four_dims(model, tmp_path):
    path, w = model
    store = tmp_path / "store"
    store.mkdir()
    q = _q8_0(w["blk.2.ffn_up.weight"])
    np.save(store / "blk.2.ffn_up.weight.Q8_0.npy", q)
    (tmp_path / "types.txt").write_text("^blk\\.2\\.ffn_up\\.weight$=q8_0\n")
    out = str(tmp_path / "out.gguf")
    paths, types = wg.write(rg.Gguf(path), out, wg.read_types(str(tmp_path / "types.txt")), str(store), file_type="Q8_0", say=lambda s: None)
    assert paths == [out] and types == {"F32": 3, "Q8_0": 1}
    g = rg.Gguf(out)
    # llama-model-loader.h's weight_name_comparer: matrices outside a layer first, then by layer number, then by name
    assert list(g.tensors) == ["output_norm.weight", "token_embd.weight", "blk.2.ffn_up.weight", "blk.10.ffn_up.weight"]
    assert g.tensors["blk.2.ffn_up.weight"].type == "Q8_0" and g.raw("blk.2.ffn_up.weight").tobytes() == q.tobytes()
    assert g.raw("token_embd.weight").tobytes() == w["token_embd.weight"].tobytes()
    assert g.tensors["output_norm.weight"].shape == (64, 1, 1, 1)  # llama-quantize writes all four dimensions
    assert g.settings["general.file_type"] == 7 and g.settings["general.quantization_version"] == 2
    assert g.settings["general.name"] == "Test"
    assert not os.path.exists(out + ".part")


def test_lists_everything_missing_before_writing(model, tmp_path):
    path, _ = model
    (tmp_path / "types.txt").write_text("ffn_up=iq2_xxs\ntoken_embd=q8_0\nnothing_here=q4_k\n")
    out = str(tmp_path / "out.gguf")
    with pytest.raises(SystemExit) as e:
        wg.write(rg.Gguf(path), out, wg.read_types(str(tmp_path / "types.txt")), str(tmp_path), say=lambda s: None)
    said = str(e.value)
    assert "blk.10.ffn_up.weight: a row of 32" in said and "blk.2.ffn_up.weight: a row of 32" in said  # IQ2_XXS takes 256
    assert "token_embd.weight: no Q8_0 version" in said and "nothing_here=Q4_K: no matrix matches" in said
    assert not os.path.exists(out) and not os.path.exists(out + ".part")


def test_refuses_to_write_over_its_template(model):
    path, _ = model
    with pytest.raises(SystemExit):
        wg.write(rg.Gguf(path), path, [], say=lambda s: None)

