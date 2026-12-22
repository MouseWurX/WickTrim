"""Everything that can be checked without a model or llama.cpp. Nothing here reads the real computer: hardware is passed in."""
import json
import os
import re

import pytest

from wicktrim import cli, core, llama, make, measure, report, text


def test_scripts_are_there():
    for s in core.SCRIPTS:
        assert os.path.isfile(os.path.join(core.folder(), s))


@pytest.mark.parametrize("given,want", [("3", ("IQ3_XXS", None)), ("4bit", ("IQ4_XS", None)), ("2 bits", ("IQ2_XXS", None)), ("q4_k_m", ("Q4_K_M", None)),
                                        ("Q4-K-M", ("Q4_K_M", None)), ("14GB", (None, 14 * 10 ** 9)), ("1.5gib", (None, 3 * 2 ** 29))])
def test_size(given, want):
    assert llama.parse_size(given) == want


def test_size_unknown():
    with pytest.raises(SystemExit, match="unknown size 'huge'"):
        llama.parse_size("huge")


def test_pattern_matches_exactly():
    names = ["blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.1.ffn_down_exps.weight", "blk.11.attn_q.weight"]
    rx = re.compile(llama.pattern(names))
    assert all(rx.search(n) for n in names)
    for n in ("blk.0.ffn_down_exps.weight", "blk.10.attn_q.weight", "blk.111.attn_q.weight", "blk.1.attn_q.bias", "xblk.1.attn_q.weight", "blk.1.attn_qxweight"):
        assert not rx.search(n), n


def test_planned_and_ladder():
    st = {"blk.0.attn_q.weight": ("Q8_0", 100, [256, 64]), "blk.0.attn_norm.weight": ("F32", 9, [256]), "blk.0.ffn_down.weight": ("Q8_0", 300, [1856, 64]),
          "blk.0.ffn_gate_inp.weight": ("F16", 9, [256, 8]), "token_embd.weight": ("Q8_0", 999, [256, 64])}
    n = llama.planned(st, set(st))
    assert n == ["blk.0.attn_q.weight", "blk.0.ffn_down.weight"]
    assert llama.planned(st, {"blk.0.attn_q.weight"}) == ["blk.0.attn_q.weight"]
    assert llama.ladder(st, n) == llama.NARROW and llama.ladder(st, n[:1]) == llama.WIDE


def test_joining_matrices_are_kept(tmp_path):
    q8 = {"token_embd.weight": ("Q8_0", 9000, [256, 64]), "output_hc_up.weight": ("Q8_0", 10, [32, 32]), "blk.0.ffn_gate_inp.weight": ("Q8_0", 60, [256, 8]),
          "blk.0.hc_attn_norm.weight": ("F32", 5, [256]), "blk.7.hc_attn_up.weight": ("Q8_0", 20, [32, 32])}
    for L in "01":
        q8.update({f"blk.{L}.attn_q.weight": ("Q8_0", 5000, [256, 64]), f"blk.{L}.hc_attn_up.weight": ("Q8_0", 20, [32, 32]), f"blk.{L}.other.weight": ("Q8_0", 4000, [256, 64])})
    planned = [f"blk.{L}.{p}.weight" for L in "01" for p in ("attn_q", "hc_attn_up")]
    got = llama.joining(q8, planned)
    # the joining ones first, planned or not; then a small weight without a price. Not: a big one, a vector, a layer that isn't planned (7), a table
    assert got == [["output_hc_up.weight"], ["blk.0.hc_attn_up.weight", "blk.1.hc_attn_up.weight"], ["blk.0.ffn_gate_inp.weight"]]
    assert ["blk.0.ffn_gate_inp.weight"] not in llama.joining(q8, planned, {"blk.0.ffn_gate_inp.weight"})
    assert llama.joining({n: v for n, v in q8.items() if "attn_q" in n}, planned[::2]) == []
    # their extra bytes come out of the plan's budget, as long as the plan still fits
    st = {n: (t, b // 2, s) for n, (t, b, s) in q8.items()}
    p = tmp_path / "p.tsv"; p.write_text("blk.0.attn_q.weight\tIQ2_XXS\t1000\t1\nblk.0.attn_q.weight\tQ8_0\t5000\t0\nblk.1.attn_q.weight\tIQ2_XXS\t1000\t1\n", encoding="utf-8")
    assert make.afford(got, q8, st, str(p), 5000) == (got, 5000 - 5 - 20 - 30)
    assert make.afford(got, q8, st, str(p), 2030) == (got[:2], 2005)
    assert make.afford(got, q8, st, str(p), 2000) == ([], 2000)


def test_pick_stock_stays_under():
    size = {t: (i + 1) * 100 for i, t in enumerate(llama.STOCK)}
    assert make.pick_stock(size.get, 520) == llama.STOCK[4]
    with pytest.raises(SystemExit, match="smallest"):
        make.pick_stock(size.get, 50)


def test_fits():
    assert make.fits(10, [8, 8]) and not make.fits(10, [8]) and make.fits(10, [], 25) and not make.fits(10, [], 24)


def test_prompts(tmp_path):
    p = tmp_path / "p.txt"; p.write_text("one\n\ntwo\n", encoding="utf-8")
    assert [m[0]["content"] for m in text.read_prompts(str(p))] == ["one", "two"]
    j = tmp_path / "p.jsonl"
    j.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "old"}]}) + "\n" + json.dumps({"prompt": "z"}), encoding="utf-8")
    assert [len(m) for m in text.read_prompts(str(j))] == [1, 1]
    j.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="line 1"):
        text.read_prompts(str(j))


def test_held_back_prompts_are_never_read():
    p = [[{"role": "user", "content": str(i)}] for i in range(40)]
    use, back = text.split_prompts(p)
    assert len(back) == 4 and len(use) == 36 and not [x for x in back if x in use]
    assert text.split_prompts(p[:3])[1] == []


def test_blend_spans():
    t, sp = text.blend([("PROMPT", "answer")], "x" * 9000, chars=6000)
    assert sp[0] == [0, 6, 0.0] and t[sp[1][0]:sp[1][1]] == "answer\n\n" and sp[1][2] == 1.0
    assert sp[-1][1] == len(t) >= 6000 and all(a[1] == b[0] for a, b in zip(sp, sp[1:]))


def test_parse_kld():
    log = "Mean    KLD:   0.041200 ±   0.002000\nSame top p:  91.50 ± 0.4 %\n"
    assert measure.parse_kld(log) == {"kld": 0.0412, "pm": 0.002, "same_top": 91.5}
    assert measure.parse_kld("nothing") is None


R = lambda k, pm=0.001: {"kld": k, "pm": pm, "same_top": 80.0}


def result(ours, stock, other=None, **more):
    t = {"WickTrim": R(ours), "stock IQ3_XXS": R(stock)}
    if other:
        t["llama.cpp planner"] = R(other)
    return {"test": t, "yours": None, "speed": {}, "sane": {"full": [True, True], "WickTrim": [True, True]}, **more}


@pytest.mark.parametrize("res,want", [
    (result(.10, .20), "better"), (result(.10, .1015), "tie"), (result(.20, .10), "worse"),
    (result(.10, .20, .05), "worse"), (result(.10, .20, .1005), "tie"), (result(.10, .20, .15), "better"),
    (result(.10, .20, yours={"WickTrim": R(.3), "stock IQ3_XXS": R(.2)}), "worse"),
    (result(.10, .20, speed={"WickTrim": 90, "stock IQ3_XXS": 100}), "slower"),
    (result(.10, .20, sane={"full": [True, False], "WickTrim": [False, True]}), "broken"),
    (result(.10, .20, sane={"full": [False, False], "WickTrim": [False, False]}), "better")])
def test_verdict(res, want):
    assert measure.verdict(res)[0] == want


def test_steps_resume_and_rerun(tmp_path):
    ran = []
    def go(size):
        s = make.Steps(str(tmp_path), say=lambda *_: None)
        s("a", [], [], lambda: ran.append("a"))
        s("b", [size], [], lambda: ran.append("b"))
        return s("c", [], [], lambda: ran.append("c") or 7)
    assert go(3) == 7 and go(3) == 7 and ran == ["a", "b", "c"]
    go(4)
    assert ran == ["a", "b", "c", "b", "c"]


def test_failed_script_shows_its_log(tmp_path):
    import sys
    with pytest.raises(core.StepFailed, match="boom"):
        core.run([sys.executable, "-c", "print('boom'); raise SystemExit(4)"], str(tmp_path / "x.log"))


@pytest.mark.parametrize("word", list(report.WORDS))
def test_report(tmp_path, word):
    res = result(.1, .2)
    i = dict(model="a/b", size="IQ3_XXS", file="b.gguf", bytes={k: 10 ** 9 for k in res["test"]}, verdict=word, why=["closer"], results=res, types={"IQ3_S": 3}, planned=3,
             prices={"state": "corrected"}, rounding={"used": False}, text={"answers": 0}, quick=True, llama_cpp="abc", sha256="0")
    report.write(str(tmp_path), i)
    t = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert report.WORDS[word] in t and "quick run" in t and "| WickTrim | 1.00 GB | 0.1000" in t and json.loads((tmp_path / "report.json").read_text())["verdict"] == word


def test_gguf_input_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a GGUF"):
        make.get_model("x.gguf", str(tmp_path))


def test_command_line_needs_a_size(capsys):
    with pytest.raises(SystemExit):
        cli.main(["make", "a/b", "--out", "x"])
    assert "--size" in capsys.readouterr().err


PRIVATE = {"a key": r"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w|\bsk-[A-Za-z0-9_-]{20,}|rpa_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE" + " KEY",
           "an e-mail address": r"[\w.+-]+@[\w-]+\.(?:com|ca|org|net|io)\b", "a private path": r"\b[A-Z]:\\[A-Za-z]|/home/[a-z]|/Users/[a-z]|/mnt/[a-z]",
           "a private link": r"claude\.ai/|MouseWurX/hand" + "offs", "an address": r"\b(?!127\.0\.0\.1)(?:\d{1,3}\.){3}\d{1,3}\b"}


def test_nothing_private_in_the_repository():
    root, bad = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), []
    for r, ds, fs in os.walk(root):
        ds[:] = [d for d in ds if d not in (".git", ".venv", "build", "dist", "target", "__pycache__", ".pytest_cache") and not d.endswith(".egg-info")]
        for f in fs:
            if f.endswith((".pyc", ".gguf", ".png")) or f == "LICENSE":
                continue
            with open(os.path.join(r, f), encoding="utf-8") as h:
                t = h.read()
            bad += [f"{f}: {what}: {m[0][:15]}" for what, rx in PRIVATE.items() for m in re.finditer(rx, t)]
    assert not bad


def test_an_answer_is_read_without_the_question():
    (france, paris), (two, four) = measure.PROMPTS
    assert measure.right(france, paris, " Paris. The capital of Italy is Rome.") and not measure.right(france, paris, " France.")
    assert measure.right(two, four, " four") and not measure.right(two, four, " two, and two plus two equals two.")


def test_the_command_starts(tmp_path, capsys):
    cli.main(["check", "--llama", str(tmp_path)])
    assert "llama.cpp in" in capsys.readouterr().out


def test_compare_says_when_a_text_is_too_short(tmp_path):
    (tmp_path / "a.gguf").write_text(""); (tmp_path / "t.txt").write_text("short")
    with pytest.raises(SystemExit, match="too short"):
        cli.main(["compare", "full.gguf", str(tmp_path / "a.gguf"), "--text", str(tmp_path / "t.txt"), "--llama", str(tmp_path)])


def test_every_step_is_listed():
    with open(make.__file__, encoding="utf-8") as f:
        used = re.findall(r'step\("([^"]+)"', f.read())
    assert tuple(used) == make.STEPS


@pytest.mark.parametrize("how", ["window", *([] if os.name == "nt" else ["kill"])])
def test_a_closed_window_or_a_kill_stops_the_run_and_its_command(tmp_path, how):
    import subprocess
    import sys
    import time
    mark = tmp_path / "alive"
    slow = f"import time\nfor _ in range(100):\n open({str(mark)!r}, 'a').write('x'); time.sleep(.05)"
    code = f"import sys; from wicktrim import core; core.stop_with_parent(); core.stop_on_signals(); core.run([sys.executable, '-c', {slow!r}], {str(tmp_path / 'log')!r})"
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, env={**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(core.__file__))})
    for _ in range(200):
        if mark.exists():
            break
        time.sleep(.05)
    p.stdin.close() if how == "window" else p.terminate()
    assert p.wait(10) == (130 if how == "window" else 143)
    n = mark.stat().st_size
    time.sleep(.3)
    assert mark.stat().st_size == n


def test_weights_written_with_four_sizes_are_read(monkeypatch):
    """newer llama-quantize writes [256, 64, 4, 1] and [256, 64, 1, 1] where the converter writes [256, 64, 4] and [256, 64]"""
    src = open(os.path.join(core.folder(), "trellis", "plain_drift.py"), encoding="utf-8").read()
    body = src[src.index("def tensor("):src.index("def drift_one(")]
    np = pytest.importorskip("numpy")
    tensor = lambda name, sizes: type("T", (), dict(name=name, shape=sizes, data=np.zeros(int(np.prod(sizes)), np.float32), tensor_type=type("Q", (), {"name": "F32"}), n_bytes=1))
    ts = [tensor("experts", [256, 64, 4, 1]), tensor("plain", [256, 64, 1, 1]), tensor("one", [256, 1, 1, 1]), tensor("old", [256, 64, 4])]
    quants = type("M", (), {"dequantize": staticmethod(lambda d, t: d)})
    monkeypatch.setitem(__import__("sys").modules, "gguf", type("G", (), {"GGUFReader": staticmethod(lambda p: type("R", (), {"tensors": ts})), "quants": quants}))
    monkeypatch.setitem(__import__("sys").modules, "gguf.quants", quants)
    scope = {"np": np, "_R": {}, "torch": type("P", (), {"from_numpy": staticmethod(lambda w: w)})}
    exec(body, scope)
    assert [scope["tensor"]("f", n)[0].shape for n in ("experts", "plain", "one", "old")] == [(4, 64, 256), (64, 256), (1, 256), (4, 64, 256)]
