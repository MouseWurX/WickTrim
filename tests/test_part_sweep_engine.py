"""part_sweep itself, in a real llama.cpp, on a tiny model of random numbers. Set WICKTRIM_LLAMA to a built llama.cpp to run this.
WICKTRIM_MADE names a folder with the program built already, and the engine's files beside it: that is how .github/workflows/engine.yml runs it on Windows"""
import os
import re
import shutil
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


def model(path, experts=0):
    w, r = gguf.GGUFWriter(path, "llama"), np.random.default_rng(5)
    if experts:
        w.add_expert_count(experts), w.add_expert_used_count(2)
    w.add_block_count(L), w.add_context_length(256), w.add_embedding_length(E), w.add_feed_forward_length(F), w.add_head_count(H), w.add_head_count_kv(H)
    w.add_layer_norm_rms_eps(1e-5), w.add_rope_dimension_count(E // H), w.add_vocab_size(V), w.add_tokenizer_model("no_vocab")
    t = {"token_embd": (V, E), "output": (V, E), "output_norm": (E,)}
    for i in range(L):
        ffn = {"ffn_gate_exps": (experts, F, E), "ffn_up_exps": (experts, F, E), "ffn_down_exps": (experts, E, F), "ffn_gate_inp": (experts, E)} if experts else {"ffn_gate": (F, E), "ffn_up": (F, E), "ffn_down": (E, F)}
        t |= {f"blk.{i}.{n}": s for n, s in {"attn_q": (E, E), "attn_k": (E, E), "attn_v": (E, E), "attn_output": (E, E), **ffn, "attn_norm": (E,), "ffn_norm": (E,)}.items()}
    for n, s in t.items():
        w.add_tensor(n + ".weight", (r.normal(size=s) / 6 if len(s) > 1 else np.ones(s)).astype(np.float32))
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
    return [n + ".weight" for n, s in t.items() if n.startswith("blk") and len(s) > 1 and not n.endswith("gate_inp")]


def words(path, ctx, pieces, first=5):
    r = np.random.default_rng(1)
    count = np.ones((pieces, ctx), np.uint8)
    count[:, :first] = count[:, -1] = 0
    with open(path, "wb") as f:
        f.write(b"WICKWORD" + struct.pack("ii", ctx, pieces) + r.integers(0, V, (pieces, ctx)).astype(np.int32).tobytes() + count.tobytes())


@pytest.fixture(scope="module")
def d(tmp_path_factory):
    d = tmp_path_factory.mktemp("engine")
    parts, bins = model(str(d / "ref.gguf")), os.path.join(LLAMA, "build", "bin")
    words(d / "a.words", 48, 5), words(d / "b.words", 64, 2)
    if made := os.environ.get("WICKTRIM_MADE"):
        [shutil.copy(os.path.join(made, x), d) for x in os.listdir(made) if x.endswith((".exe", ".dll"))]
    else:
        subprocess.run([sys.executable, os.path.join(SCRIPTS, "part_sweep.py"), "build", "--llama", LLAMA, "--bin", bins, "--out", str(d / "part_sweep")], check=True)
    subprocess.run([os.path.join(bins, "llama-quantize"), str(d / "ref.gguf"), str(d / "done.gguf"), "Q4_0"], check=True, capture_output=True)
    T = ["Q8_0", "Q4_0", "Q5_0", "Q8_0", "Q4_1"]
    plans = {"p1": [(n, "@" + T[i % 5]) for i, n in enumerate(parts)], "file": [(n, str(d / "done.gguf")) for n in parts], "p2": [(n, "@" + T[i % 3]) for i, n in enumerate(parts[4:])],
             "mixed": [(n, str(d / "done.gguf") if i % 2 else "@Q5_0") for i, n in enumerate(parts)], "p1-again": [(n, "@" + T[i % 5]) for i, n in enumerate(parts)]}
    (d / "plans.tsv").write_text("".join(f"{k}\t{n}\t{x}\n" for k, p in plans.items() for n, x in p))
    (d / "ones.tsv").write_text("".join(f"one|{n}|Q4_0\t{n}\t@Q4_0\n" for n in parts[:7]))
    return d


def read(d, name, arms, *more, ref="ref.gguf"):
    (d / ("cache-" + name)).mkdir()
    r = subprocess.run([str(d / "part_sweep"), "--ref", str(d / ref), "--threads", "2", "--ngl", "0", "--cache", str(d / ("cache-" + name)), "--words", f"a={d / 'a.words'}", "--words", f"b={d / 'b.words'}",
                        "--arms", str(d / arms), "--out", str(d / (name + ".tsv")), *more], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:]
    assert not list((d / ("cache-" + name)).iterdir())   # squeezed weights are deleted as the sweep goes, or a long one would fill the drive
    got = {tuple(x[:2]): x[2:6] for x in (l.split("\t") for l in (d / (name + ".tsv")).read_text().splitlines())}
    return got, (d / (name + ".tsv.pieces")).read_text()


def test_plans_made_ahead_score_the_same(d):
    """also with weights from a finished file, which crashed once"""
    ahead, now = read(d, "ahead", "plans.tsv", "--hold", "1"), read(d, "now", "plans.tsv", "--hold", "0")
    assert ahead == now and len(ahead[0]) == 10
    assert ahead[0]["p1", "a"] == ahead[0]["p1-again", "a"] and ahead[0]["file", "a"] != ahead[0]["p1", "a"]


def test_folder_names_with_accents_and_spaces(d):
    there = d / "d\u00e9j\u00e0 vu"
    there.mkdir()
    for x in ("ref.gguf", "done.gguf", "a.words", "b.words", "ones.tsv"):
        shutil.copy(d / x, there / x)
    (there / "part_sweep").symlink_to(d / "part_sweep") if os.name != "nt" else [shutil.copy(x, there) for x in d.glob("part_sweep.exe")] + [os.link(x, there / x.name) for x in d.glob("*.dll")]
    assert read(there, "one", "ones.tsv") == read(d, "plain", "ones.tsv")


def test_pieces_side_by_side_score_the_same(d):
    one, three = read(d, "one", "ones.tsv"), read(d, "three", "ones.tsv", "--together", "3")
    assert set(one[0]) == set(three[0]) and all(abs(float(one[0][k][0]) - float(three[0][k][0])) <= 0.01 * float(one[0][k][0]) + 1e-6 for k in one[0])


@pytest.fixture(scope="module")
def start(d):
    """a model with experts, squeezed already"""
    parts, bins = model(str(d / "full.gguf"), experts=4), os.path.join(LLAMA, "build", "bin")
    squeeze = lambda a, b, t, *x: subprocess.run([os.path.join(bins, "llama-quantize"), *x, str(d / a), str(d / b), t], check=True, capture_output=True)
    squeeze("full.gguf", "start.gguf", "Q5_0")
    squeeze("start.gguf", "of-start.gguf", "Q4_0", "--allow-requantize")
    kinds = {t.name: t.tensor_type.name for t in gguf.GGUFReader(d / "of-start.gguf").tensors}
    parts = [n for n, t in kinds.items() if t == "Q4_0"]
    (d / "whole.tsv").write_text("".join(f"{k}\t{n}\t{x}\n" for k, x in (("ours", "@Q4_0"), ("theirs", str(d / "of-start.gguf")), ("ours-again", "@Q4_0")) for n in parts))
    (d / "alone.tsv").write_text("".join(f"one|{n}|{t}\t{n}\t@{t}\n" for n in parts for t in ("Q4_0", "Q8_0")))
    words(d / "half.words", 64, 6, first=32)
    return parts


def test_a_squeezed_start_reads_like_the_finished_file(d, start):
    """every matrix moved to Q4_0 in its place in a Q5_0 start must score what llama.cpp's own tool finds for the finished Q4_0 file"""
    scores = read(d, "squeezed", "whole.tsv", "--words", f"half={d / 'half.words'}", ref="start.gguf")[0]
    assert scores["ours", "half"] == scores["theirs", "half"] == scores["ours-again", "half"]
    env = ["--threads", "2", "--ngl", "0"]
    subprocess.run([str(d / "part_sweep"), "--ref", str(d / "start.gguf"), *env, "--words", f"half={d / 'half.words'}", "--base", str(d / "start.kld")], check=True, capture_output=True)
    r = subprocess.run([os.path.join(LLAMA, "build", "bin", "llama-perplexity"), "-m", str(d / "of-start.gguf"), "--kl-divergence", "--kl-divergence-base", str(d / "start.kld"), "-t", "2", "-ngl", "0"], capture_output=True, text=True)
    theirs = float(re.search(r"Mean\s+KLD:\s+([\d.]+)", r.stdout + r.stderr)[1])
    assert abs(float(scores["ours", "half"][0]) / theirs - 1) < 0.01


def test_parts_of_a_squeezed_start_alone(d, start):
    kept = read(d, "alone-1", "alone.tsv", ref="start.gguf")[0]
    assert len(kept) == 2 * 2 * len(start) and all(float(kept[f"one|{n}|Q4_0", "a"][0]) > 0 for n in start)
    without = read(d, "alone-2", "alone.tsv", "--hold", "0", ref="start.gguf")[0]
    assert kept == without   # the start comes back after every test, or the scores would drift


def test_the_engines_own_rounding_shows(d, start):
    """a weight moved to the type it holds goes there as numbers: nothing changes but what the engine rounds, and that is what the test must show"""
    kinds = {t.name: t.tensor_type.name for t in gguf.GGUFReader(d / "start.gguf").tensors}
    (d / "same.tsv").write_text("".join(f"one|{n}|{kinds[n]}\t{n}\t@{kinds[n]}\n" for n in start))
    scores = read(d, "same-1", "same.tsv", ref="start.gguf")[0]
    assert all(0 < float(v[0]) < 0.01 for v in scores.values())


def test_a_sweep_is_read_one_way(d, start):
    read(d, "way", "ones.tsv")
    r = subprocess.run([str(d / "part_sweep"), "--ref", str(d / "ref.gguf"), "--own-type", "--ngl", "0", "--words", f"a={d / 'a.words'}", "--arms", str(d / "ones.tsv"), "--out", str(d / "way.tsv")], capture_output=True, text=True)
    assert r.returncode and "go on the same way" in r.stderr
