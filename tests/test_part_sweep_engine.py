"""part_sweep itself, in a real llama.cpp, on a tiny model of random numbers. Set WICKTRIM_LLAMA to a built llama.cpp to run this: our build machines have none"""
import os
import struct
import subprocess
import sys

import gguf
import numpy as np
import pytest

LLAMA = os.environ.get("WICKTRIM_LLAMA")
SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "src", "wicktrim", "scripts")
pytestmark = pytest.mark.skipif(not LLAMA, reason="WICKTRIM_LLAMA names no llama.cpp")
E, F, V, H, L = 64, 128, 300, 4, 3


def model(path):
    w, r = gguf.GGUFWriter(path, "llama"), np.random.default_rng(5)
    w.add_block_count(L), w.add_context_length(256), w.add_embedding_length(E), w.add_feed_forward_length(F), w.add_head_count(H), w.add_head_count_kv(H)
    w.add_layer_norm_rms_eps(1e-5), w.add_rope_dimension_count(E // H), w.add_vocab_size(V), w.add_tokenizer_model("no_vocab")
    t = {"token_embd": (V, E), "output": (V, E), "output_norm": (E,)}
    for i in range(L):
        t |= {f"blk.{i}.{n}": s for n, s in {"attn_q": (E, E), "attn_k": (E, E), "attn_v": (E, E), "attn_output": (E, E), "ffn_gate": (F, E), "ffn_up": (F, E), "ffn_down": (E, F), "attn_norm": (E,), "ffn_norm": (E,)}.items()}
    for n, s in t.items():
        w.add_tensor(n + ".weight", (r.normal(size=s) / 6 if len(s) > 1 else np.ones(s)).astype(np.float32))
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
    return [n + ".weight" for n, s in t.items() if n.startswith("blk") and len(s) > 1]


def words(path, ctx, pieces):
    r = np.random.default_rng(1)
    count = np.ones((pieces, ctx), np.uint8)
    count[:, :5] = count[:, -1] = 0
    with open(path, "wb") as f:
        f.write(b"WICKWORD" + struct.pack("ii", ctx, pieces) + r.integers(0, V, (pieces, ctx)).astype(np.int32).tobytes() + count.tobytes())


@pytest.fixture(scope="module")
def d(tmp_path_factory):
    d = tmp_path_factory.mktemp("engine")
    parts, bins = model(str(d / "ref.gguf")), os.path.join(LLAMA, "build", "bin")
    words(d / "a.words", 48, 5), words(d / "b.words", 64, 2)
    subprocess.run([sys.executable, os.path.join(SCRIPTS, "part_sweep.py"), "build", "--llama", LLAMA, "--bin", bins, "--out", str(d / "part_sweep")], check=True)
    subprocess.run([os.path.join(bins, "llama-quantize"), str(d / "ref.gguf"), str(d / "done.gguf"), "Q4_0"], check=True, capture_output=True)
    T = ["Q8_0", "Q4_0", "Q5_0", "Q8_0", "Q4_1"]
    plans = {"p1": [(n, "@" + T[i % 5]) for i, n in enumerate(parts)], "file": [(n, str(d / "done.gguf")) for n in parts], "p2": [(n, "@" + T[i % 3]) for i, n in enumerate(parts[4:])],
             "mixed": [(n, str(d / "done.gguf") if i % 2 else "@Q5_0") for i, n in enumerate(parts)], "p1-again": [(n, "@" + T[i % 5]) for i, n in enumerate(parts)]}
    (d / "plans.tsv").write_text("".join(f"{k}\t{n}\t{x}\n" for k, p in plans.items() for n, x in p))
    (d / "ones.tsv").write_text("".join(f"one|{n}|Q4_0\t{n}\t@Q4_0\n" for n in parts[:7]))
    return d


def read(d, name, arms, *more):
    (d / ("cache-" + name)).mkdir()
    r = subprocess.run([str(d / "part_sweep"), "--ref", str(d / "ref.gguf"), "--threads", "2", "--ngl", "0", "--cache", str(d / ("cache-" + name)), "--words", f"a={d / 'a.words'}", "--words", f"b={d / 'b.words'}",
                        "--arms", str(d / arms), "--out", str(d / (name + ".tsv")), *more], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:]
    got = {tuple(x[:2]): x[2:6] for x in (l.split("\t") for l in (d / (name + ".tsv")).read_text().splitlines())}
    return got, (d / (name + ".tsv.pieces")).read_text()


def test_plans_made_ahead_score_the_same(d):
    """also with weights from a finished file, which crashed once"""
    ahead, now = read(d, "ahead", "plans.tsv", "--hold", "1"), read(d, "now", "plans.tsv", "--hold", "0")
    assert ahead == now and len(ahead[0]) == 10
    assert ahead[0]["p1", "a"] == ahead[0]["p1-again", "a"] and ahead[0]["file", "a"] != ahead[0]["p1", "a"]


def test_pieces_side_by_side_score_the_same(d):
    one, three = read(d, "one", "ones.tsv"), read(d, "three", "ones.tsv", "--together", "3")
    assert set(one[0]) == set(three[0]) and all(abs(float(one[0][k][0]) - float(three[0][k][0])) <= 0.01 * float(one[0][k][0]) + 1e-6 for k in one[0])
