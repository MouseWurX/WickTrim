"""Everything that can be checked without a model or llama.cpp. Nothing here reads the real computer: hardware is passed in."""
import json
import os
import re
import sys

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


def test_joining_matrices_are_kept():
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


def test_small_matrices_and_the_plan_share_one_budget(tmp_path):
    q8 = {"a": ("Q8_0", 5000, []), "b": ("Q8_0", 5000, []), "h": ("Q8_0", 400, []), "r": ("Q8_0", 60, []), "output.weight": ("Q8_0", 3000, [])}
    st = {n: (t, b // 2, s) for n, (t, b, s) in q8.items()}
    prices, more = tmp_path / "p.tsv", tmp_path / "parts.tsv"
    rows = lambda least: "".join(f"{n}\tIQ2_XXS\t{b}\t1\n{n}\tQ8_0\t{q8[n][1]}\t0\n" for n, b in least.items())
    small, names = [["h"], ["r"]], ["a", "b", "h"]   # h has a price, r has none
    prices.write_text(rows({"a": 1000, "b": 1000, "h": 100}), encoding="utf-8")
    assert make.settle(small, q8, st, names, [str(prices)]) == (small, {"a", "b"}, 5000 - 200 - 30)
    prices.write_text(rows({"a": 2400, "b": 2390, "h": 100}), encoding="utf-8")   # room for h only
    assert make.settle(small, q8, st, names, [str(prices)]) == (small[:1], {"a", "b"}, 4800)
    prices.write_text(rows({"a": 2500, "b": 2500, "h": 100}), encoding="utf-8")   # no room: h goes back into the plan
    assert make.settle(small, q8, st, names, [str(prices)]) == ([], {"a", "b", "h"}, 5200)
    more.write_text(rows({"output.weight": 1000}), encoding="utf-8")              # the head can spare some, so both fit again
    assert make.settle(small, q8, st, [*names, "output.weight"], [str(prices), str(more)]) == (small, {"a", "b", "output.weight"}, 6500 - 200 - 30)
    prices.write_text(rows({"a": 4000, "b": 4000, "h": 100}), encoding="utf-8")
    assert make.settle(small, q8, st, names, [str(prices)]) is None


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


def test_an_old_score_is_not_used_for_a_new_file(tmp_path, monkeypatch):
    ran, f = [], tmp_path / "plan.gguf"

    def run(cmd, log, env=None):
        ran.append(log)
        base = cmd[-1] if str(cmd[-1]).endswith(".part") else None
        with open(base or log, "w", encoding="utf-8") as h:
            h.write("Mean    KLD:   0.0412 ± 0.0020\n")
    monkeypatch.setattr(core, "run", run)
    ll = type("L", (), {"__getitem__": lambda s, k: k, "env": lambda s, *a: {}})()
    score = lambda chunks=8: measure.kld(ll, "ref", "text", {"plan": str(f)}, str(tmp_path), chunks, 512, "probe")
    f.write_text("a"); os.utime(f, (1, 1))
    score(); score()
    assert len(ran) == 2            # the full model once, the file once
    os.utime(f, (4e9, 4e9)); score()
    assert len(ran) > 2             # the file was written again after its score
    n = len(ran); os.utime(f, (1, 1)); score(16)
    assert len(ran) == n + 2        # another length of text: the full model's odds are made again too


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
    (result(.10, .20, speed={"WickTrim": 89, "stock IQ3_XXS": 100}), "slower"),
    (result(.10, .20, speed={"WickTrim": 91, "stock IQ3_XXS": 100}), "better"),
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
            if f.endswith((".pyc", ".gguf", ".png", ".ico")) or f == "LICENSE":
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
    src = open(os.path.join(core.folder(), "plain_drift.py"), encoding="utf-8").read()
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


def test_types_for_the_head_and_the_embeddings_fit_their_rows():
    assert "IQ4_XS" in llama.part_types(2048) and all(t in ("Q4_0", "Q5_0", "Q8_0") for t in llama.part_types(1888))


def test_squeezed_weights_nobody_planned_are_named():
    st = {"blk.0.a.weight": ("IQ3_XXS", 1, [256, 8]), "blk.1.a.weight": ("IQ3_XXS", 1, [256, 8, 1, 1]), "blk.0.b.weight": ("Q8_0", 1, [256, 8]),
          "blk.0.n.weight": ("F32", 1, [256]), "per_layer_token_embd.weight": ("Q4_0", 1, [128, 8]), "output.weight": ("Q6_K", 1, [256, 8])}
    assert llama.squeezed(st, {"output.weight"}) == {"a.weight": "IQ3_XXS", "per_layer_token_embd.weight": "Q4_0"}


def test_scripts_price_the_parts_the_way_the_model_feels_them(tmp_path):
    """the head's price is its real KLD: a head that is not changed costs nothing, and one that is costs what the odds say"""
    np, torch = pytest.importorskip("numpy"), pytest.importorskip("torch")
    import importlib.util
    spec = importlib.util.spec_from_file_location("parts_drift", core.script("parts_drift.py"))
    P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    torch.manual_seed(0)
    W, h, w = torch.randn(50, 64), torch.randn(200, 64), torch.ones(200)
    assert abs(P.head_cost(W, W, h, w, 1.0, 200, 1000, "cpu")) < 1e-9
    Q = W + 0.05 * torch.randn_like(W)
    lp, lq = torch.log_softmax(h @ W.T, -1), torch.log_softmax(h @ Q.T, -1)
    assert abs(P.head_cost(W, Q, h, w, 1.0, 200, 1000, "cpu") - float((lp.exp() * (lp - lq)).sum(-1).mean())) < 1e-5


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_every_function_the_guide_names_is_there():
    """docs/method-to-code.md is only useful while it is right"""
    guide = open(os.path.join(HERE, "docs", "method-to-code.md"), encoding="utf-8").read()
    checked = 0
    for row in re.findall(r"^\|(.+)\|$", guide, re.M):
        cells = [c.strip() for c in row.split(" | ")]
        if len(cells) != 3:
            continue
        files = re.findall(r"`([\w/-]+\.(?:py|sh))`", cells[1])
        paths = [os.path.join(HERE, f) if "/" in f else os.path.join(core.FOLDER, f) for f in files]
        code = "".join(open(p, encoding="utf-8").read() for p in paths)
        for name in re.findall(r"`([A-Za-z_][\w.]*)`", cells[2]):
            checked += 1
            assert re.search(rf"(def|class) {name.split('.')[-1]}\b", code), f"{name} is not in {files}"
    assert checked > 40


def test_links_between_our_pages_lead_somewhere():
    for page in ("README.md", "CONTRIBUTING.md", "CREDITS.md", "docs/limits.md", "docs/method.md", "docs/method-to-code.md", "docs/news.md", "docs/reproduce.md", "docs/results.md", "docs/studies.md", "runs/README.md", "src/wicktrim/scripts/README.md"):
        s = open(os.path.join(HERE, page), encoding="utf-8").read()
        for to in re.findall(r"\]\((?!https?:|mailto:)([^)\s]+)\)", s):
            path, _, spot = to.partition("#")
            there = os.path.normpath(os.path.join(HERE, os.path.dirname(page), path)) if path else os.path.join(HERE, page)
            assert os.path.exists(there), f"{page} links {to}"
            if spot:
                heads = re.findall(r"^#+ (.+)$", open(there, encoding="utf-8").read(), re.M)
                names = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}
                assert spot in names, f"{page} links {to}"


def test_the_published_plans_come_out_of_the_published_prices():
    pytest.importorskip("numpy")
    import subprocess
    import sys
    p = subprocess.run([sys.executable, os.path.join(HERE, "tools", "rebuild_plans.py")], capture_output=True, text=True)
    lines = [x for x in p.stdout.split("\n") if x]
    assert p.returncode == 0 and len(lines) == 19 and all(": 0 of " in x for x in lines), p.stdout + p.stderr


def test_the_in_between_qwen4_plans_come_out_as_used():
    import subprocess
    import sys
    p = subprocess.run([sys.executable, os.path.join(HERE, "runs", "qwen4-in-between", "plan.py")], capture_output=True, text=True)
    off = re.findall(r"^\d+ GB: (\d+) of 340", p.stdout, re.M)
    assert p.returncode == 0 and off == ["0", "0", "0", "1"], p.stdout + p.stderr


def test_code_to_test_on_is_from_other_projects(tmp_path):
    import io
    import zipfile
    asked = []

    def get(url):
        asked.append(url)
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for n in ("x.c", "src/y.py", "src/z.js", "src/w.rs", "lib/v.js", "serde/src/u.rs", "src/t.c", "docs/no.md"):
                z.writestr(f"top-1/{n}", f"{url} {n}\r\n" * 5)
        return b.getvalue()
    c = text.code(str(tmp_path), get)
    projects = [[repo for repo, _, _ in x] for x in text.CODE.values()]
    assert len(sum(projects, [])) == len(set(sum(projects, []))) == len(asked)   # no project is in two parts
    for part, p in c.items():
        with open(p, encoding="utf-8", newline="") as f:
            t = f.read()
        assert all(repo in t for repo, _, _ in text.CODE[part]) and "no.md" not in t and "\r" not in t
    n = len(asked); text.code(str(tmp_path), get)
    assert len(asked) == n   # downloaded once


def test_texts_take_turns():
    a, b = "aaa\n" * 10, "bb\n" * 3
    t = text.turns([a, b], 5)
    assert t.startswith("aaa\naaa\nbb\nbb\naaa\n") and sorted(t) == sorted(a + b)
    assert len(text.turns([a, b], 5, 12)) < 24


def test_a_win_on_prose_does_not_hide_a_loss_on_code():
    res = result(0.10, 0.20)
    assert measure.verdict({**res, "code": {"WickTrim": R(0.05), "stock IQ3_XXS": R(0.09)}})[0] == "better"
    assert measure.verdict({**res, "code": {"WickTrim": R(0.09), "stock IQ3_XXS": R(0.09)}})[0] == "better"
    word, why = measure.verdict({**res, "code": {"WickTrim": R(0.12), "stock IQ3_XXS": R(0.09)}})
    assert word == "worse" and any("on code" in w and "further" in w for w in why)


def test_a_remade_plan_is_the_one_reported(tmp_path):
    from wicktrim import gate
    p, l = tmp_path / "plan.json", tmp_path / "plan.lines"
    p.write_text(json.dumps({"used": 5, "drift": 1, "types": {"Q8_0": 2}, "tensors": {"blk.0.attn_q.weight": "Q8_0", "blk.1.attn_q.weight": "Q8_0"}}))
    l.write_text("^blk\\.0\\.attn_q\\.weight$=iq2_xxs\n^blk\\.1\\.attn_q\\.weight$=q8_0\n^output\\.weight$=q5_k\n")
    make.use_types(str(p), gate.Gate.read_types(str(l)), str(tmp_path / "plan-2.json"))
    assert "drift" in json.loads(p.read_text())   # the first plan stays as it was: the gate may be asked about it again
    assert json.loads((tmp_path / "plan-2.json").read_text()) == {"used": 5, "types": {"IQ2_XXS": 1, "Q8_0": 1}, "tensors": {"blk.0.attn_q.weight": "IQ2_XXS", "blk.1.attn_q.weight": "Q8_0"}}


def test_the_file_to_beat_has_a_name_of_its_own():
    assert make.beat_name("x/other-IQ3_S.gguf", {}) == "other-IQ3_S"
    assert make.beat_name("WickTrim.gguf", {}) == "WickTrim (to beat)"


def test_forward_tune_turns_the_right_channels_by_the_right_amount():
    np = pytest.importorskip("numpy")
    import importlib.util
    spec = importlib.util.spec_from_file_location("forward_tune", os.path.join(core.FOLDER, "forward_tune.py"))
    T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
    # Q8_0: 32 weights a block, one f16 scale in front of 32 whole numbers
    scales, codes = np.array([[1.0, 2.0], [0.5, 4.0]], np.float16), np.arange(128, dtype=np.int8).reshape(2, 2, 32)
    raw = np.concatenate([scales[..., None].view(np.uint8), codes.view(np.uint8)], -1).reshape(2, -1)
    assert T.scale_rows("Q8_0", 34, 2, raw, np.array([1.25, 0.8]))
    blocks = raw.reshape(2, 2, 34)
    assert np.allclose(np.ascontiguousarray(blocks[..., :2]).view(np.float16)[..., 0], [[1.25, 2.5], [0.4, 3.2]], atol=2e-3)
    assert (blocks[..., 2:].view(np.int8) == codes).all()      # the codes stay as they are
    assert not T.scale_rows("Q1_X", 34, 2, raw, np.ones(2))    # a type it does not know is left alone
    gain = lambda full, squeezed: T.gains(full, squeezed, 0.5, 0.8, 1.25)
    assert np.allclose(gain(np.array([1.0, 16.0, 1.21, 0.01]), np.ones(4)), [1, 1.25, 1.21 ** 0.25, 0.8])
    names = {f"blk.0.{n}.weight": 4 for n in ("attn_norm", "ffn_norm", "attn_q", "ffn_up", "ffn_down")} | {"output_norm.weight": 4, "output.weight": 4}
    sound = {n: np.ones(4) for n in names if "norm" not in n}
    edits = T.plan_edits(names, sound, sound, gain)
    assert {n: how for n, (how, _) in edits.items()} == {"blk.0.attn_norm.weight": "norm", "blk.0.ffn_norm.weight": "norm", "blk.0.ffn_up.weight": "rows", "output_norm.weight": "norm"}
    assert all((g == 1).all() for _, g in edits.values())      # a file that sounds like the full model is not touched


def test_the_graphs_match_their_numbers_and_the_readme_says_them_in_words():
    import importlib.util
    spec = importlib.util.spec_from_file_location("figure", os.path.join(HERE, "tools", "figure.py"))
    figure = importlib.util.module_from_spec(spec); spec.loader.exec_module(figure)
    with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    drawn = {}
    for name, words, svg in figure.graphs(figure.load()):
        drawn[name] = svg
        assert f"![{words}](docs/graphs/{name})" in readme, name
    folder = os.path.join(HERE, "docs", "graphs")
    assert sorted(os.listdir(folder)) == sorted(drawn), "run python tools/figure.py"
    for name, svg in drawn.items():
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            assert f.read() == svg, f"{name}: run python tools/figure.py"


def test_the_planning_studies_come_out_of_their_scores():
    pytest.importorskip("numpy")
    sys.path.insert(0, os.path.join(HERE, "runs", "plan-method"))
    try:
        import compare as c
    finally:
        sys.path.pop(0)
    q, g, every = "qwen3-0.6b.tsv", "granite-1b.tsv", c.EVERY
    sizes = [s for s in dict.fromkeys(s for s, _ in c.read(q)[0]) if s != "other"]
    assert len(sizes) == 6
    assert [f"{100 * c.against(q, p, every, sizes)[0]:.1f}" for p in ("one test a part", "calculated, no tests", "four layers tested, the rest assumed")] == ["1.9", "28.9", "7.4"]
    assert f"{100 * c.against(q, 'one test a part', 'calculated, no tests', sizes)[0]:.0f}" == "-21"
    assert [f"{100 * c.against(g, every, 'plain file, one type', s)[0]:.1f}" for s in (["2.0625"], ["3.0625"], ["2.0625", "3.0625"])] == ["3.6", "2.0", "2.8"]


def test_no_test_of_a_part_is_missing_in_study_49():
    folder = os.path.join(HERE, "runs", "qwen06-program")
    with open(os.path.join(folder, "tests.tsv"), encoding="utf-8") as f:
        done = {tuple(line.split("\t")[:2]) for line in f}
    parts, types, texts = ({k[0].split("|")[1] for k in done}, {k[0].split("|")[2] for k in done}, {k[1] for k in done})
    assert (len(parts), len(types), texts, len(done)) == (197, 24, {"wiki", "code"}, 197 * 24 * 2)
