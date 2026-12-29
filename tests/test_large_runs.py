"""The two things that save paid time in a large run: writing the full GGUF with several processes, and rounding that goes on where it stopped."""

import json
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
torch = pytest.importorskip("torch")

from wicktrim import core

SCRIPTS = core.folder()


def write(path, tensors, one_by_one=True):
    w = gguf.GGUFWriter(str(path), "llama")
    for name, (data, kind) in tensors.items():
        w.add_tensor(name, gguf.quants.quantize(data, kind), raw_dtype=kind)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    if one_by_one:
        w.write_tensors_to_file()
    else:
        sys.path.insert(0, SCRIPTS)
        import fast_convert

        fast_convert.write_tensors(w, 3)
    w.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="it uses fork")
def test_several_writers_make_the_same_file(tmp_path):
    r, Q = np.random.default_rng(0), gguf.GGMLQuantizationType
    # odd sizes, so that there are gaps between the tensors and after the last one
    ts = {f"blk.{i}.w": (r.normal(size=(5 + i, 33)).astype(np.float32), Q.BF16 if i % 2 else Q.F32) for i in range(9)}
    write(tmp_path / "a.gguf", ts)
    write(tmp_path / "b.gguf", ts, one_by_one=False)
    assert (tmp_path / "a.gguf").read_bytes() == (tmp_path / "b.gguf").read_bytes()


def test_rounding_goes_on_where_it_stopped(tmp_path):
    r, Q = np.random.default_rng(0), gguf.GGMLQuantizationType
    ws = {f"blk.{i}.ffn_up.weight": r.normal(size=(16, 64)).astype(np.float32) for i in range(3)}
    write(tmp_path / "ref.gguf", {k: (v, Q.F32) for k, v in ws.items()})
    write(tmp_path / "file.gguf", {k: (v, Q.Q5_0) for k, v in ws.items()})
    (tmp_path / "hess").mkdir()
    for k in ws:
        x = torch.from_numpy(r.normal(size=(256, 64)) @ r.normal(size=(64, 64))).float()
        torch.save({"H_in": x.T @ x / 256, "n": 256}, tmp_path / "hess" / f"{k}.pt")

    from gatekit import passed
    passed(tmp_path, str(tmp_path / "ref.gguf"), "Q5_0")
    bare = subprocess.run([sys.executable, os.path.join(SCRIPTS, "iq_round.py"), "--ref", "ref.gguf", "--file", "file.gguf", "--hess", "hess", "--out", "x.gguf"], cwd=tmp_path, capture_output=True)
    assert bare.returncode == 2 and not (tmp_path / "x.gguf").exists()   # no rounding without a gate

    def go(out, *more):
        a = ["--gate", "gate", "--ref", "ref.gguf", "--file", "file.gguf", "--hess", "hess", "--out", out, "--device", "cpu", "--report", out + ".json", *more]
        p = subprocess.run([sys.executable, os.path.join(SCRIPTS, "iq_round.py"), *a], cwd=tmp_path, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return p.stdout

    go("whole.gguf")
    whole = (tmp_path / "whole.gguf").read_bytes()
    assert whole != (tmp_path / "file.gguf").read_bytes()
    assert not list(tmp_path.glob("*.part*"))

    # what a run leaves that was killed in its second tensor: one tensor finished and noted, a broken second note
    part, notes = tmp_path / "again.gguf.part", tmp_path / "again.gguf.part.jsonl"

    def killed():
        script = os.path.join(SCRIPTS, "iq_round.py")
        code = f"""
import runpy, sys, torch
sys.argv = [{script!r}, "--gate", "gate", "--ref", "ref.gguf", "--file", "file.gguf", "--hess", "hess", "--out", "again.gguf", "--device", "cpu"]
real, seen = torch.load, []
def load(*a, **k):
    seen.append(1)
    if len(seen) == 2:
        raise KeyboardInterrupt
    return real(*a, **k)
torch.load = load
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        assert subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True).returncode
        assert part.exists() and len(notes.read_text().splitlines()) == 2
        with open(notes, "a") as f:
            f.write('{"name": "blk.1.ffn')

    killed()
    said = go("again.gguf")
    assert "going on after 1 finished" in said and "blk.0." not in said
    assert (tmp_path / "again.gguf").read_bytes() == whole
    a, b = (json.loads((tmp_path / f"{n}.gguf.json").read_text()) for n in ("whole", "again"))
    assert a == b
    assert not list(tmp_path.glob("*.part*"))

    # by three programs at once, and by two computers of which one is lost: the same file
    side = [sys.executable, os.path.join(SCRIPTS, "side_by_side.py"), "round", "--readers"]
    own = [sys.executable, os.path.join(SCRIPTS, "iq_round.py"), "--gate", "gate", "--ref", "ref.gguf", "--file", "file.gguf", "--hess", "hess", "--device", "cpu", "--out"]
    p = subprocess.run([*side, "3", "--", *own, "three.gguf", "--report", "three.gguf.json"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.count("is there from a share") == 3, p.stdout + p.stderr
    assert (tmp_path / "three.gguf").read_bytes() == whole and not (tmp_path / "three.gguf.shares").exists()
    assert json.loads((tmp_path / "three.gguf.json").read_text()) == a
    assert subprocess.run([*side, "1", "--share", "2/2", "--", *own, "two.gguf"], cwd=tmp_path, capture_output=True).returncode == 0
    raw = sorted((tmp_path / "two.gguf.shares").glob("*.raw"))
    assert len(raw) == 1 and not (tmp_path / "two.gguf").exists()
    assert "is there from a share" in go("two.gguf") and (tmp_path / "two.gguf").read_bytes() == whole
    # a share that was damaged on its way is not used
    assert subprocess.run([*side, "1", "--share", "2/2", "--", *own, "two.gguf"], cwd=tmp_path, capture_output=True).returncode == 0
    raw[0].write_bytes(bytes(len(raw[0].read_bytes())))
    assert "is there from a share" not in go("two.gguf") and (tmp_path / "two.gguf").read_bytes() == whole

    # what is kept serves the next file with the same matrices, and not one with other settings
    assert "earlier run" not in go("first.gguf", "--keep", "kept") and (tmp_path / "first.gguf").read_bytes() == whole
    assert go("second.gguf", "--keep", "kept").count("is there from an earlier run") == 3 and (tmp_path / "second.gguf").read_bytes() == whole
    assert "earlier run" not in go("third.gguf", "--keep", "kept", "--sweeps", "1")

    # other settings: nothing of the old work is used
    killed()
    said = go("again.gguf", "--sweeps", "1")
    assert "going on" not in said and "blk.0." in said


def test_the_1_75_bit_type_reads_and_writes_as_gguf_does():
    sys.path.insert(0, SCRIPTS)
    import iq_round

    r = np.random.default_rng(0)
    raw = r.integers(0, 256, (48, 56), dtype=np.uint8)
    raw[:, 55] = (raw[:, 55] & 15) | 0x20   # the scale's top 4 bits: a small positive number, never an infinity
    d, ls, idx, neg = iq_round.unpack("IQ1_M", raw)
    values = iq_round.grid_of("IQ1_M")[idx].reshape(48, 256) * np.repeat(d[:, None] * (1 + 2 * ls), 16, 1)
    assert not neg.any() and np.array_equal(values.astype(np.float32), gguf.quants.IQ1_M.dequantize_blocks(raw).astype(np.float32))
    assert np.array_equal(iq_round.pack("IQ1_M", d, ls, idx, neg), raw)
    x = torch.from_numpy(r.normal(size=(600, 256)) @ (np.eye(256) + 0.05 * r.normal(size=(256, 256)))).float()
    H, W = (x.T @ x)[None], torch.from_numpy(r.normal(size=(1, 48, 256)) * float(np.median(d * 8))).float()
    new, before, after = iq_round.improve("IQ1_M", raw, W, H)
    assert after < 0.7 * before
    err = lambda b: float((((torch.from_numpy(gguf.quants.IQ1_M.dequantize_blocks(b)).float() - W[0]) @ H[0]) * (torch.from_numpy(gguf.quants.IQ1_M.dequantize_blocks(b)).float() - W[0])).sum())
    assert err(new) < 0.7 * err(raw)


def test_the_1_5_bit_type_reads_and_writes_as_gguf_does():
    sys.path.insert(0, SCRIPTS)
    import iq_round

    r = np.random.default_rng(1)
    raw = r.integers(0, 256, (48, 50), dtype=np.uint8)
    raw[:, 1] = (raw[:, 1] & 3) | 0x20   # the f16 scale: a small positive number, never an infinity
    d, ls, idx, neg = iq_round.unpack("IQ1_S", raw)
    values = iq_round.grid_of("IQ1_S")[idx].reshape(48, 256) * np.repeat(d[:, None] * (1 + 2 * ls), 32, 1)
    assert not neg.any() and np.array_equal(values.astype(np.float32), gguf.quants.IQ1_S.dequantize_blocks(raw).astype(np.float32))
    assert np.array_equal(iq_round.pack("IQ1_S", d, ls, idx, neg), raw)
    x = torch.from_numpy(r.normal(size=(600, 256)) @ (np.eye(256) + 0.05 * r.normal(size=(256, 256)))).float()
    H, W = (x.T @ x)[None], torch.from_numpy(r.normal(size=(1, 48, 256)) * float(np.median(d * 8))).float()
    new, before, after = iq_round.improve("IQ1_S", raw, W, H)
    assert after < 0.7 * before
    deq = lambda b: torch.from_numpy(gguf.quants.IQ1_S.dequantize_blocks(b)).float()
    err = lambda b: float((((deq(b) - W[0]) @ H[0]) * (deq(b) - W[0])).sum())
    assert err(new) < 0.7 * err(raw)
    # every sub-block keeps one shift for its four groups
    _, _, idx2, _ = iq_round.unpack("IQ1_S", new)
    sh = idx2.reshape(48, 8, 4) >> 11
    assert (sh == sh[..., :1]).all()
