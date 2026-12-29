"""A model that can see: its picture reader is tested, planned, weighed and judged like the rest, and nothing goes on without it."""
import hashlib
import json
import os
import sys
import types

import pytest

from gatekit import pg, ps
from wicktrim import make, measure, pictures

EYE = {"v.blk.0.attn_q.weight": (1024, 1024, 2, "BF16"), "v.blk.0.ln1.weight": (1024, 1, 1, "F32"), "mm.fc.weight": (1024, 1024, 2, "BF16")}
MODEL = {f"blk.{l}.{n}.weight": (1024, 1024, 2, "BF16") for l in range(2) for n in ("attn_q", "ffn_up")}


@pytest.fixture
def seeing(tmp_path, monkeypatch):
    """a finished sweep of a model that can see. a, write(leave out this text of the picture reader's tests, or of the others)"""
    monkeypatch.setattr(ps, "tensors", lambda p: EYE if p.endswith("eye") else MODEL)
    monkeypatch.setattr(ps, "important", lambda p: {"im": set(MODEL), "eye-im": set(EYE)}.get(os.path.basename(p or ""), set()))   # Windows puts a drive before it
    P = lambda n: str(tmp_path / n)
    (tmp_path / "config.json").write_text('{"vision_config": {}}')
    a = types.SimpleNamespace(config=P("config.json"), eye="/eye", eye_imatrix="/eye-im", ref="/ref", imatrix="/im", dir=str(tmp_path), also="", squeezed_start=False, texts=[], prices=P("prices.tsv"), out=P("prices.tsv"), mix=[])
    ps.cmd_arms(a)
    tests = [l.split("\t") for l in (tmp_path / "arms.tsv").read_text().splitlines()]

    def write(eye_texts=("pictures",), texts=(*ps.TEXTS, "pictures")):
        with open(tmp_path / "sweep.tsv", "w") as f:
            f.writelines(f"{k}\t{x}\t{0.01 * 4 ** (4 - ps.bits(t[1:]))!r}\t0\n" for k, n, t in tests for x in (eye_texts if n in EYE else texts))
    write()
    return a, tests, write


def stops(fn, a, capsys):
    with pytest.raises(SystemExit) as e:
        fn(a)
    assert e.value.code == ps.STOP
    return capsys.readouterr().out


def test_every_matrix_of_the_picture_reader_is_tested_at_every_size(seeing, tmp_path):
    a, tests, _ = seeing
    at = {n: {t for _, m, t in tests if m == n} for n in (*EYE, *MODEL)}
    assert at["v.blk.0.attn_q.weight"] == at["mm.fc.weight"] == at["blk.0.attn_q.weight"] and len(at["mm.fc.weight"]) == len(ps.TYPES.split())
    assert not at["v.blk.0.ln1.weight"]   # one row: llama.cpp leaves it alone
    words = [l.split("\t")[1] for l in (tmp_path / "text-arms.tsv").read_text().splitlines()]
    assert set(words) == set(MODEL) and len(words) == sum(n in MODEL for _, n, _ in tests)
    ps.cmd_count(a)


def test_a_model_that_sees_can_not_be_tested_without_its_picture_reader(seeing, capsys):
    a, *_ = seeing
    a.eye = None
    assert "this model can see" in stops(ps.cmd_arms, a, capsys)
    a.eye = "/eye"
    a.eye_imatrix = None
    assert "importance data" in stops(ps.cmd_arms, a, capsys)
    open(a.config, "w").write("{}")
    assert "names no part" in stops(ps.cmd_arms, a, capsys)


def test_the_weights_say_it_too_when_the_config_uses_another_word(tmp_path):
    c = tmp_path / "config.json"
    c.write_text('{"eyesight": {}}')

    def weights(*names):
        b = json.dumps(dict.fromkeys(names, {})).encode()
        (tmp_path / "model.safetensors").write_bytes(len(b).to_bytes(8, "little") + b)
    assert not ps.sees(c)
    weights("model.layers.0.self_attn.q_proj.weight", "model.embed_tokens.weight", "lm_head.weight")
    assert not ps.sees(c)
    for n in ("model.visual.blocks.0.attn.qkv.weight", "vision_tower.encoder.layers.0.fc1.weight", "model.multi_modal_projector.linear_1.weight"):
        weights("lm_head.weight", n)
        assert ps.sees(c), n


def test_pictures_left_out_stop_everything(seeing, capsys):
    a, _, write = seeing
    write(texts=ps.TEXTS)   # the model's own parts, never read on pictures
    assert "missing" in stops(ps.cmd_count, a, capsys).lower()
    write(eye_texts=())     # the picture reader's parts, never read at all
    assert "missing" in stops(ps.cmd_count, a, capsys).lower()
    write(texts=("pictures",))
    stops(ps.cmd_count, a, capsys)


def test_the_picture_readers_parts_are_priced_on_pictures_and_cost_nothing_elsewhere(seeing):
    a, *_ = seeing
    ps.cmd_prices(a)
    _, P, _ = ps.own_prices(a)
    # each text counts the same, so a text's scores are taken as shares of its sum: over 6 parts on pictures, over 4 on the others. All parts cost 1 here
    n = len(ps.TEXTS)
    assert P["mm.fc.weight"]["Q4_K"] == pytest.approx(P["blk.0.attn_q.weight"]["Q4_K"] * (1 / 6) / (n / 4 + 1 / 6))


def test_a_win_without_pictures_is_no_win(seeing):
    a, *_ = seeing
    assert pg.lost_texts(ps.TEXTS, a.dir) == "pictures" and not pg.lost_texts((*ps.TEXTS, "pictures"), a.dir) and not pg.lost_texts(ps.TEXTS)


def test_a_plan_is_split_over_the_two_files():
    own, eye = ps.apart({"blk.0.x": "Q4_K", "v.blk.0.x": "Q8_0"}, {"v.blk.0.x"})
    assert own == {"blk.0.x": "Q4_K"} and eye == {"v.blk.0.x": "Q8_0"}


def test_the_picture_reader_counts_for_the_size(tmp_path):
    def f(name, n):
        (tmp_path / name).write_bytes(b"GGUF" + bytes(n - 4))
        return str(tmp_path / name)
    assert make.to_beat([f("a.gguf", 1000), f("b.gguf", 900)], [f("ea.gguf", 100), f("eb.gguf", 200)]) == 1100
    with pytest.raises(SystemExit):
        make.to_beat([f("a.gguf", 1000), f("b.gguf", 1000)], [f("ea.gguf", 100), f("eb.gguf", 200)])   # the same model size, but not the same size
    with pytest.raises(SystemExit, match="one picture reader"):
        make.to_beat([f("a.gguf", 1000), f("b.gguf", 1000)], [f("ea.gguf", 100)])


def test_no_picture_is_in_two_parts_and_all_are_here():
    seen = {}
    drawn = 0
    for part, L in pictures.ASK.items():
        for name, (first, *rest) in L.items():
            if isinstance(first, tuple):
                key = first[3]
            else:
                rest, drawn = [first, *rest], drawn + 1
                with open(os.path.join(pictures.HERE, part, name + ".png"), "rb") as f:
                    key = hashlib.sha256(f.read()).hexdigest()
            assert seen.setdefault(key, part) == part and len(rest) == (2 if part == "test" else 1), name
    assert {p: len(L) for p, L in pictures.ASK.items()} == {"train": 12, "valid": 12, "test": 24} and len(seen) == 48 and drawn == 24
    assert make.SEEN <= len(pictures.ASK["valid"])


def test_a_picture_that_changed_on_the_way_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not the photo it was"):
        pictures.every(str(tmp_path), get=lambda *x: b"something else")


def test_questions_and_answers_come_back_as_they_went(tmp_path):
    pytest.importorskip("numpy")
    from wicktrim.scripts import words
    rows = [("a.png", "<image>What is it?", "A caf\u00e9.\n"), ("b.png", "Q", "")]
    words.save_looks(str(tmp_path / "x"), rows)
    assert words.load_looks(str(tmp_path / "x")) == rows


@pytest.mark.skipif(os.name == "nt", reason="the stand-in reader is a script")
def test_every_file_is_read_with_its_own_picture_reader(tmp_path):
    said = tmp_path / "said"
    fake = tmp_path / "reader"
    fake.write_text(f"""#!{sys.executable}
import sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
if "--keep-odds" in a: open(a["--keep-odds"], "w").write("x")
else:
    open({str(said)!r}, "a").write(a["--ref"] + " " + a["--mmproj"] + "\\n")
    open(a["--out"], "w").write("file\\tpictures\\t0.5\\t0.01\\t90.0\\t100\\n")
""")
    fake.chmod(0o755)
    ll = types.SimpleNamespace(reader=str(fake), env=lambda tool=None: dict(os.environ))
    got = measure.look(ll, "full", "full-eye", "q.looks", {"ours": ("a", "ea"), "theirs": ("b", "eb"), "old": ("c", "ec")}, str(tmp_path), "t", {"old": {"kld": 1, "pm": 0, "same_top": 1}})
    assert said.read_text().split("\n")[:2] == ["a ea", "b eb"] and len(said.read_text().split("\n")) == 3
    assert list(got) == ["ours", "theirs", "old"] and got["ours"] == {"kld": 0.5, "pm": 0.01, "same_top": 90.0}


def test_a_plan_that_only_squeezes_the_picture_reader_is_not_rounded():
    """it once was, and the run ended with an error right after its plan had won"""
    types = {"blk.0.ffn_up.weight": "Q8_0", "token_embd.weight": "Q5_1", "v.blk.0.ffn_up.weight": "IQ3_XXS"}
    assert not make.to_round(types, {"v.blk.0.ffn_up.weight"})
    assert make.to_round({**types, "blk.0.ffn_up.weight": "Q4_K"}, {"v.blk.0.ffn_up.weight"})
    assert make.to_round(types)   # a model that can't see has no such parts
