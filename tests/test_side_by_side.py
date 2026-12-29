"""One list of tests read by several readers: what comes together must be what one reader gives, and nothing else may be joined"""
import json
import os
import subprocess
import sys

import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "src", "wicktrim", "scripts")
sys.path.insert(0, SCRIPTS)
import side_by_side as sbs  # noqa: E402

# stands in for part_sweep: a score that hangs on the test and the text only. Card BAD stops after two tests, as a lost card would
READER = """
import os, sys, zlib
a = sys.argv[1:]; one = lambda k: a[a.index(k) + 1]
texts = [a[i + 1].split("=")[0] for i, x in enumerate(a) if x == "--words"]
names = list(dict.fromkeys(l.split("\\t")[0] for l in open(one("--arms"))))
have = {tuple(l.split("\\t")[:2]) for l in open(one("--out"))} if os.path.exists(one("--out")) else set()
card, bad, off = os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("BAD"), float(os.environ.get("OFF", 0))
print("part_sweep: the full model's own perplexity on wiki: 9.9")
with open(one("--out"), "a") as o, open(one("--out") + ".pieces", "a") as p:
    for i, n in enumerate(["(again)", *names]):
        if card is not None and card == bad and i == 3:
            o.write("half a li"); o.flush(); sys.exit(1)
        for t in texts:
            if (n, t) not in have:
                k = 1e-5 if n == "(again)" else zlib.crc32((n + t).encode()) / 2**32 * (1 + off)
                o.write(f"{n}\\t{t}\\t{k:.8g}\\t0.1\\t99\\t10\\t0.1\\n"); p.write(f"{n}\\t{t}\\t{k:.6g} \\t0.1\\n")
"""


@pytest.fixture
def d(tmp_path):
    (tmp_path / "reader.py").write_text(READER, encoding="utf-8")
    (tmp_path / "arms.tsv").write_text("".join(f"one|w{i}|Q4\tw{i}\t@Q4\n" for i in range(11)), encoding="utf-8")
    (tmp_path / "wiki.words").write_text("some words", encoding="utf-8")
    (tmp_path / "code.words").write_text("other words", encoding="utf-8")
    return tmp_path


def read(d, out, *more, env=None, tool=(), what="wiki.words"):
    cmd = [sys.executable, str(d / "reader.py"), "--words", f"wiki={d / what}", "--words", f"code={d / 'code.words'}", *tool]
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "side_by_side.py"), "run", "--arms", str(d / "arms.tsv"), "--out", str(d / out), "--threads", "2", *more, "--", *cmd],
                       capture_output=True, text=True, env={**os.environ, **(env or {})})
    return r.returncode, r.stdout + r.stderr


def join(d, *shares):
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "side_by_side.py"), "join", "--arms", str(d / "arms.tsv"), "--out", str(d / "all.tsv"), *(str(d / s) for s in shares)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def rows(d, out):
    return [sorted((d / (out + x)).read_text().splitlines()) for x in ("", ".pieces")]


def test_several_readers_give_what_one_gives(d):
    assert read(d, "one.tsv", "--readers", "1")[0] == 0
    rc, said = read(d, "three.tsv", "--readers", "3")
    assert rc == 0 and "11 tests on wiki, code, each there once" in said, said
    assert rows(d, "one.tsv") == rows(d, "three.tsv") and len(rows(d, "one.tsv")[0]) == 24


def test_a_lost_card_loses_nothing(d):
    read(d, "one.tsv", "--readers", "1")
    rc, said = read(d, "out.tsv", "--cards", "0,1,2", env={"BAD": "1"})
    assert rc == 0 and "stopped (exit 1)" in said, said
    assert rows(d, "one.tsv") == rows(d, "out.tsv")


def test_a_run_goes_on_but_only_the_same_way(d):
    rc, said = read(d, "out.tsv", "--cards", "1", env={"BAD": "0"})
    assert rc and "no reader is left" in said and len(rows(d, "out.tsv")[0]) == 6
    rc, said = read(d, "out.tsv", "--cards", "1", tool=("--together", "4"))
    assert rc and "another --together" in said
    assert read(d, "out.tsv", "--cards", "1")[0] == 0 and len(rows(d, "out.tsv")[0]) == 24


def test_several_computers_and_what_may_not_be_joined(d):
    read(d, "one.tsv", "--readers", "1")
    for k in (1, 2, 3):
        assert read(d, f"s{k}.tsv", "--readers", "2", "--share", f"{k}/3")[0] == 0
    rc, said = join(d, "s1.tsv", "s2.tsv")
    assert rc and "missing" in said and not (d / "all.tsv").exists()
    rc, said = join(d, "s1.tsv", "s2.tsv", "s3.tsv")
    assert rc == 0, said
    assert rows(d, "one.tsv") == rows(d, "all.tsv")
    (d / "other.words").write_text("not the same words", encoding="utf-8")
    for more, why in (({"what": "other.words"}, "another --words"), ({"tool": ("--kv", "loops=2")}, "another --kv"), ({"env": {"OFF": "0.1"}}, "does not agree"), ({"share": "2/3"}, "read twice")):
        os.path.exists(d / "x.tsv") and [os.remove(d / f) for f in ("x.tsv", "x.tsv.pieces", "x.tsv.made.json")]
        assert read(d, "x.tsv", "--readers", "1", "--share", more.pop("share", "3/3"), **more)[0] == 0
        rc, said = join(d, "s1.tsv", "s2.tsv", "x.tsv")
        assert rc and why in said, (why, said)
    m = json.loads((d / "s3.tsv.made.json").read_text())
    (d / "s3.tsv.made.json").write_text(json.dumps({**m, "card": "another card"}))
    assert "another kind of card" in join(d, "s1.tsv", "s2.tsv", "s3.tsv")[1]


def test_a_finished_file_counts_by_what_is_in_it(d):
    def arms(name, what):
        (d / name).write_text(what)
        (d / "arms.tsv").write_text("".join(f"plan{i}\tw{i}\t{d / name}\n" for i in range(5)))
    for k, (name, what) in enumerate((("a.gguf", "one"), ("elsewhere.gguf", "one"), ("b.gguf", "two")), 1):
        arms(name, what)
        assert read(d, f"s{k}.tsv", "--readers", "1", "--share", f"{min(k, 2)}/2")[0] == 0
    assert join(d, "s1.tsv", "s2.tsv")[0] == 0
    assert "another finished file" in join(d, "s1.tsv", "s3.tsv")[1]


def test_memory_ahead_stays_in_the_rented_part(tmp_path, monkeypatch):
    real = open
    monkeypatch.setattr(sbs, "LIMITS", str(tmp_path))
    monkeypatch.setattr("builtins.open", lambda f, *a, **k: real(tmp_path / "meminfo" if f == "/proc/meminfo" else f, *a, **k))
    (tmp_path / "meminfo").write_text("MemTotal: 900000000 kB\nMemAvailable: 800000000 kB\n")
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "memory.limit_in_bytes").write_text("40000000000\n")
    assert sbs.hold(["part_sweep-1"], 2) == ["--hold", "10.00"]
    (tmp_path / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    assert sbs.hold(["part_sweep-1"], 2) == ["--hold", "204.80"]
    (tmp_path / "memory.max").write_text("8000000000\n")
    assert sbs.hold(["part_sweep-1"], 2) == ["--hold", "2.00"]


def test_time_and_cost():
    T = {n: (h, x) for n, h, x in sbs.costs(1000, 3.6, 2.0, 0, 30)}
    assert T[1] == (1.5, 3.0) and abs(T[10][0] - 0.602) < 1e-9 and abs(T[10][1] - 12.04) < 1e-9
    assert sbs.chosen("3", 8) == ["0", "1", "2"] and sbs.chosen("0,1;2,3", 8) == ["0,1", "2,3"] and sbs.chosen(None, 2) == ["0", "1"]


def test_cards_in_lots_that_hold_the_model():
    from wicktrim.make import lots
    G = 10**9
    assert lots(8 * G, [48 * G] * 4) == ["0", "1", "2", "3"]
    assert lots(60 * G, [48 * G] * 5) == ["0,1", "2,3"]   # the fifth has no partner
    assert lots(200 * G, [48 * G] * 2) == [] and lots(8 * G, []) == []


def test_rounders_share_the_processor(monkeypatch):
    """two of them on two cards each started a thread for every core, and a matrix of 4 seconds took 133"""
    monkeypatch.setattr(sbs, "cores", lambda: 8)
    assert sbs.rounder("1", 2)["OMP_NUM_THREADS"] == "4" and sbs.rounder("1", 2)["CUDA_VISIBLE_DEVICES"] == "1"
    assert sbs.rounder(None, 3)["OMP_NUM_THREADS"] == "2" and sbs.rounder("0", 16)["OMP_NUM_THREADS"] == "1"
