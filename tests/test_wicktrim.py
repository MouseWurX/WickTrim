"""Everything that can be checked without a model or llama.cpp. Nothing here reads the real computer: hardware is passed in."""
import json
import os
import re
import sys

import pytest

from wicktrim import cli, core, gate, llama, make, measure, report, text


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


def test_planned():
    st = {"blk.0.attn_q.weight": ("Q8_0", 100, [256, 64]), "blk.0.attn_norm.weight": ("F32", 9, [256]), "blk.0.ffn_down.weight": ("Q8_0", 300, [1856, 64]),
          "blk.0.ffn_gate_inp.weight": ("F16", 9, [256, 8]), "token_embd.weight": ("Q8_0", 999, [256, 64])}
    n = llama.planned(st, set(st))
    assert n == ["blk.0.attn_q.weight", "blk.0.ffn_down.weight"]
    assert llama.planned(st, {"blk.0.attn_q.weight"}) == ["blk.0.attn_q.weight"]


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


def kinds_of_text(folder, leave=(), **other):
    """small files of all seven kinds, as every() names them, and their chats as written"""
    S = {k: "" if k in leave else other.get(k) or "".join(f"{k} line {i}\n" for i in range(9000)) for k in text.KINDS}
    files = {}
    for k in S:
        files[k] = {"train": str(folder / f"{k}-train.{'json' if k in text.CHATS else 'txt'}")}
        chats = [{"messages": [{"role": "user", "content": "question"}, {"role": "assistant", "content": S[k][i:i + 900]}], "tools": []} for i in range(0, min(len(S[k]), 60000), 900)]
        with open(files[k]["train"], "w", encoding="utf-8", newline="") as f:
            f.write(json.dumps(chats) if k in text.CHATS else S[k])
    return files, {k: [[("question", S[k][i:i + 900])] for i in range(0, min(len(S[k]), 60000), 900)] for k in text.CHATS}


def test_every_kind_must_be_in_the_text_that_it_learns_from(tmp_path):
    files, chats = kinds_of_text(tmp_path)
    had = text.learned(files, chats, 400_000)[2]
    assert abs(sum(had.values()) - 1) < 1e-9 and min(had.values()) > 0.05
    text.covered(had)
    text.covered(text.learned(files, chats, 400_000, pairs=[("prompt", "my own answer. " * 200)] * 40)[2])   # your own prompts don't push a kind out
    for k in text.KINDS:
        with pytest.raises(SystemExit, match=re.escape(text.KINDS[k])):
            text.covered(text.learned(*kinds_of_text(tmp_path, leave=[k]), 400_000)[2])
    with pytest.raises(SystemExit, match="math"):   # a kind that nobody counted is missing too
        text.covered({k: x for k, x in had.items() if k != "math"})


def test_words_that_two_kinds_share_count_for_both(tmp_path):
    science = "".join(f"science line {i}\n" for i in range(9000))
    had = text.learned(*kinds_of_text(tmp_path, science=science, medicine=science), 400_000)[2]
    assert had["science"] == had["medicine"] > 0.2
    text.covered(had)


def test_a_missing_kind_stops_the_run_before_the_model_is_fetched(tmp_path, monkeypatch):
    fetched = []
    monkeypatch.setattr(make, "get_model", lambda *x: fetched.append(x) or (_ for _ in ()).throw(SystemExit("fetched")))
    monkeypatch.setattr(make, "Llama", lambda *_: type("L", (dict,), {"root": "", "missing": lambda s: [], "compiler_missing": lambda s: "", "has_planner": lambda s: True})())
    run = lambda **x: cli.main(["make", "some/model", "--size", "4", "--out", str(tmp_path / "out")])
    for leave, why in ((["tools"], "tool calls"), (["math"], "math")):
        monkeypatch.setattr(text, "every", lambda _, leave=leave: kinds_of_text(tmp_path, leave)[0])
        with pytest.raises(SystemExit, match=why):
            run()
        assert not fetched
    monkeypatch.setattr(text, "every", lambda _: kinds_of_text(tmp_path)[0])
    with pytest.raises(SystemExit, match="fetched"):
        run()


def test_blend_spans():
    t, sp = text.blend([("PROMPT", "answer")], "x" * 9000, chars=6000)
    assert sp[0] == [0, 6, 0.0] and t[sp[1][0]:sp[1][1]] == "answer\n\n" and sp[1][2] == 1.0
    assert sp[-1][1] == len(t) >= 6000 and all(a[1] == b[0] for a, b in zip(sp, sp[1:]))


def test_chats_get_their_share():
    chats = [[(f"<ask{i}>" * 10, f"say{i}" * 40), ("<more>", "end")] for i in range(50)]
    t, sp = text.blend([], "x" * 90000, chars=60000, turn={"before": "<", "after": ">"}, chats=chats, share=6)
    assert all(a[1] == b[0] for a, b in zip(sp, sp[1:])) and sp[-1][1] == len(t)
    chatted = len(t) - t.count("x") - 2 * t.count("<" + "x")
    assert 0.12 < chatted / len(t) < 0.22 and "<more>end<" in t   # a chat stays in one piece
    assert {w for a, b, w in sp if t[a:b].startswith("<ask")} == {0.0} and {w for a, b, w in sp if t[a:b].startswith("say")} == {1.0}


ARTICLE = """==== Front
J Test
A. Person, Some Street 1
==== Body
Abstract
""" + "We measured it. " * 60 + """
Methods
""" + "Then again. " * 60 + """
References
1. Somebody else, 2020
"""


def test_an_article_is_cut_to_its_own_words(tmp_path, monkeypatch):
    t = text.article(ARTICLE)
    assert t.startswith("Abstract") and "Methods" in t and "Person" not in t and "Somebody" not in t
    b = ARTICLE.encode()
    one = (("PMC1.1", __import__("hashlib").md5(b).hexdigest()),)
    monkeypatch.setattr(text, "PAPERS", {"medicine": dict.fromkeys(("train", "valid", "test"), one)})
    p = text.papers(str(tmp_path), "medicine", get=lambda u: b)
    assert (tmp_path / "medicine-test.txt").read_text() == t and set(p) == {"train", "valid", "test"}
    assert text.papers(str(tmp_path), "medicine", get=None) == p   # read once
    os.remove(p["test"])
    with pytest.raises(SystemExit, match="not the article"):
        text.papers(str(tmp_path), "medicine", get=lambda u: b + b"!")


def test_no_source_is_in_two_parts():
    for d in (text.CODE, text.MATH, *text.PAPERS.values()):
        assert len({x[0] for part in d.values() for x in part}) == sum(map(len, d.values())) and all(d[s] for s in ("train", "valid", "test"))
    articles = [x[0] for d in text.PAPERS.values() for part in d.values() for x in part]
    assert len(articles) == len(set(articles))


def test_no_function_is_in_two_parts(tmp_path):
    chat = lambda *names: {"tools": json.dumps([{"type": "function", "function": {"name": n}} for n in names]),
                           "conversations": [{"from": "system", "value": "s"}, {"from": "human", "value": "q"}, {"from": "gpt", "value": '<tool_call>\n{"name": "%s", "arguments": {}}\n</tool_call>' % names[0]}]}
    data = [chat(f"job{chr(97 + i % 26)}{i // 26}x") for i in range(60) for _ in range(9)] + [chat(f"job{chr(97 + i)}0x", f"job{chr(98 + i)}0x") for i in range(20)]
    data.append({**chat("quiet"), "conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "no call"}]})
    p = text.tools(str(tmp_path), get=lambda u: json.dumps(data))
    got = {s: json.load(open(f)) for s, f in p.items()}
    names = {s: {x["function"]["name"] for c in cs for x in c["tools"]} for s, cs in got.items()}
    assert all(names.values()) and not names["train"] & names["test"] and not names["valid"] & names["test"] and not names["train"] & names["valid"]
    one = [c["tools"][0]["function"]["name"] for c in got["test"] if len(c["tools"]) == 1]
    assert max(map(one.count, one)) == 5 and got["test"][0]["messages"][0] == {"role": "user", "content": "q"} and "quiet" not in str(got)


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


def test_the_last_test_uses_the_checks_scores(tmp_path, monkeypatch):
    """the rivals were read on the same words before the rounding: only the new file is read again"""
    d = tmp_path / "gate" / "scores" / "judge-wiki"; d.mkdir(parents=True)
    (d / "kld.tsv").write_text("PLAN\t0.05\t0.001\t90.5\nbig-Q2_K\t0.07\t0.002\t\n")
    g = gate.Gate(str(tmp_path / "gate"), str(tmp_path), type("L", (), {"__getitem__": lambda s, k: k, "env": lambda s, *a: {}})())
    had = g.scores("wiki", {"big-Q2_K (someone)": "/x/big-Q2_K.gguf", "stock": "/x/stock.gguf"})
    assert had == {"PLAN": {"kld": 0.05, "pm": 0.001, "same_top": 90.5}, "big-Q2_K (someone)": {"kld": 0.07, "pm": 0.002, "same_top": None}}
    assert g.scores("code", {}) == {}
    read = []

    def run(cmd, log, env=None):
        read.append(os.path.basename(log))
        with open(cmd[-1] if str(cmd[-1]).endswith(".part") else log, "w", encoding="utf-8") as h:
            h.write("Mean    KLD:   0.0412 ± 0.0020\n")
    monkeypatch.setattr(core, "run", run)
    ours = tmp_path / "ours.gguf"; ours.write_text("a"); os.utime(ours, (1, 1))
    ll = type("L", (), {"__getitem__": lambda s, k: k, "env": lambda s, *a: {}})()
    files = {"WickTrim": str(ours), "big-Q2_K (someone)": "/x/big-Q2_K.gguf"}
    r = measure.kld(ll, "ref", "text", files, str(tmp_path), 1, 512, "t", {k: v for k, v in had.items() if k in files})
    assert list(r) == list(files) and r["WickTrim"]["kld"] == 0.0412 and r["big-Q2_K (someone)"]["kld"] == 0.07 and read == ["base.log", "WickTrim.log"]
    read.clear()
    assert measure.kld(ll, "ref", "text", {"a": "x"}, str(tmp_path), 1, 512, "u", {"a": {"kld": 1}}) == {"a": {"kld": 1}} and not read


def test_tests_on_other_words_go(tmp_path):
    f, d = tmp_path / "sweep.tsv", str(tmp_path)
    def fill():
        for x in (f, tmp_path / "sweep.tsv.pieces"):
            x.write_text("a\twiki\t1\t0\na\tcode\t2\t0\nb\twi")   # the last line was cut short by a kill
    make.same_words(d, {"wiki": "1", "code": "2"}); fill()
    make.same_words(d, {"wiki": "1", "code": "2", "medicine": "3"})
    assert f.read_text() == "a\twiki\t1\t0\na\tcode\t2\t0\n" == (tmp_path / "sweep.tsv.pieces").read_text()
    make.same_words(d, {"wiki": "1", "code": "other words"})
    assert f.read_text() == "a\twiki\t1\t0\n"
    os.remove(tmp_path / "words.json"); make.same_words(d, {"wiki": "1"})
    assert f.read_text() == ""   # nobody knows what it was read on


def test_a_killed_reader_goes_on_after_its_last_test(tmp_path):
    f, tries, said = tmp_path / "sweep.tsv", [], []

    def read(until):
        tries.append(1)
        with open(f, "a") as o:
            o.write("a test\n" if len(tries) <= until else "")
        if len(tries) < 3:
            raise core.StepFailed("killed")
        return True
    assert make.keep_going(lambda: read(3), str(f), said.append) and len(tries) == 3 and len(said) == 2
    tries.clear()
    with pytest.raises(core.StepFailed):
        make.keep_going(lambda: read(0), str(f), said.append)
    assert len(tries) == 1


def test_half_a_line_of_a_killed_reader_is_read_again(tmp_path):
    from wicktrim.scripts import part_sweep
    f, g = tmp_path / "sweep.tsv", tmp_path / "sweep.tsv.pieces"
    row, piece = "{}\twiki\t0.1\t0.01\t99\t10\t1\n", "{}\twiki\t0.1 0.2\t0.3\n"
    f.write_text(row.format("a") + row.format("b") + row.format("c") + "d\twiki\t0.0002"), g.write_text(piece.format("a") + piece.format("b") + "c\twi")
    assert part_sweep.mend(str(f)) == {("a", "wiki"), ("b", "wiki")}
    assert f.read_text() == row.format("a") + row.format("b") and g.read_text() == piece.format("a") + piece.format("b")
    f.write_text(f.read_text() + "x\twiki\t0.0002one|y\twiki\t0.1\t0.01\t99\t10\t1\n")   # two rows glued into one
    assert part_sweep.mend(str(f)) == {("a", "wiki"), ("b", "wiki")} and "one|y" not in f.read_text()
    assert part_sweep.mend(str(tmp_path / "none.tsv")) == set()


def test_texts_are_read_in_rounds_that_fit_in_memory():
    need = {"wiki": 3, "code": 3, "math": 2, "tools": 9}
    assert make.together(need, 100) == [["wiki", "code", "math", "tools"]] == make.together(need, float("inf"))
    assert make.together(need, 6) == [["wiki", "code"], ["math"], ["tools"]]
    assert make.together(need, -5) == [["wiki"], ["code"], ["math"], ["tools"]]   # never a text left out
    assert make.free_memory() is None or make.free_memory() > 0


def test_odds_cut_short_by_a_full_disk_are_not_kept(tmp_path, monkeypatch):
    def run(cmd, log, env=None):
        with open(log, "w") as f:
            f.write("E kl_divergence: failed reading log-probs for chunk 20")
        if "--kl-divergence" not in cmd:
            open(cmd[-1], "w").close()
    monkeypatch.setattr(core, "run", run)
    class Tools(dict):
        def env(self, tool): return {}
    f = tmp_path / "f.gguf"; f.write_bytes(b"x")
    with pytest.raises(core.StepFailed, match="disk is free"):
        measure.kld(Tools({"llama-perplexity": "p"}), "ref", "text", {"f": str(f)}, str(tmp_path), 1, 512, "t")
    assert not list(tmp_path.rglob("base.kld"))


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
    res = {**result(.1, .2), "medicine": result(.1, .2)["test"]}
    i = dict(model="a/b", size="IQ3_XXS", beat=None, perplexity={"wiki": 32.0, "code": 3.0}, warnings=["reads wiki badly"], file="b.gguf", bytes={k: 10 ** 9 for k in res["test"]}, verdict=word, why=["closer"], results=res, types={"IQ3_S": 3}, planned=3,
             count=["Tested at every size: 3 of 3 parts (36 of 36 tests)"], gate={"against": "stock IQ3_XXS"}, rounding={"used": True, "texts": {"math": {"plan": {"kld": .3}, "rounded": {"kld": .2}}}}, text={"answers": 0}, llama_cpp="abc", sha256="0")
    report.write(str(tmp_path), i)
    t = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert report.WORDS[word] in t and "3 of 3 parts" in t and "Warning: reads wiki badly." in t and "stock IQ3_XXS" in t and "| WickTrim | 1.00 GB | 0.1000" in t and "## Test: medicine" in t and "math 0.3000 and 0.2000" in t and json.loads((tmp_path / "report.json").read_text())["verdict"] == word


def test_gguf_input_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a GGUF"):
        make.get_model("x.gguf", str(tmp_path))


def test_a_size_is_optional_but_not_two(capsys, monkeypatch):
    from wicktrim import look
    monkeypatch.setattr(look, "model", lambda *_: {"weights": 6e8})
    monkeypatch.setattr(cli, "run", lambda a, info: 0)
    assert cli.main(["make", "a/b", "--out", "x"]) == 0
    assert "size: 4 bits, picked for you" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["make", "a/b", "--out", "x", "--size", "3", "--beat", "y.gguf"])
    assert "not both" in capsys.readouterr().err


def test_a_missing_compiler_is_said_before_anything_is_downloaded(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(make.Llama, "missing", lambda s: [])
    monkeypatch.setattr(make, "get_model", lambda *_: pytest.fail("it began"))
    with pytest.raises(SystemExit, match="C\\+\\+ compiler"):   # no llama.cpp source in this folder
        make.make(SimpleNamespace(out=str(tmp_path / "o"), beat=None, size="3", llama=str(tmp_path), prompts=None, model="a/b", text=None))


def test_a_rival_file_replaced_under_its_name_counts_as_another(tmp_path):
    from wicktrim import gate
    f = tmp_path / "a.gguf"
    f.write_bytes(b"one"); old = make.sha256(f), gate.digest([f])
    f.write_bytes(b"two")
    assert make.sha256(f) != old[0] and gate.digest([f]) != old[1]
    assert "beaten = [sha256(f) for f in (*(a.beat or []), *(a.beat_eye or []))]" in open(make.__file__, encoding="utf-8").read()


PRIVATE = {"a key": r"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w|\bsk-[A-Za-z0-9_-]{20,}|rpa_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE" + " KEY",
           "an e-mail address": r"[\w.+-]+@[\w-]+\.(?:com|ca|org|net|io)\b", "a private path": r"\b[A-Z]:\\[A-Za-z]|/home/[a-z]|/Users/[a-z]|/mnt/[a-z]",
           "a private link": r"claude\.ai/|MouseWurX/hand" + "offs", "an address": r"\b(?!127\.0\.0\.1)(?:\d{1,3}\.){3}\d{1,3}\b"}


def test_nothing_private_in_the_repository():
    root, bad = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), []
    for r, ds, fs in os.walk(root):
        ds[:] = [d for d in ds if d not in (".git", ".venv", "build", "dist", "target", "__pycache__", ".pytest_cache") and not d.endswith(".egg-info")]
        for f in fs:
            if f == ".git" or f.endswith((".pyc", ".gguf", ".png", ".ico")) or f == "LICENSE":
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


def test_the_tests_are_held_against_whole_layouts_as_hard_as_the_file_asked_for(tmp_path):
    f = tmp_path / "p.tsv"
    kinds = {"IQ2_XXS": 26, "IQ3_XXS": 38, "Q4_K": 56, "Q8_0": 106}
    names = ["token_embd.weight", *(f"blk.{i}.ffn_up.weight" for i in range(12))]
    f.write_text("".join(f"{n}\t{t}\t{b}\t{1 / b}\n" for n in names for t, b in kinds.items()) + "blk.0.attn_norm.weight\tF32\t9\t0\n")
    P = make.price_table(str(f))
    assert set(P) == set(names)
    M = make.mixed(P, 38 * len(names))
    assert set(M) == {"flat", "low", "front", "back"} and all(set(x) == set(names) for x in M.values())
    assert set(M["flat"].values()) == {"IQ3_XXS"} and set(M["low"].values()) == {"IQ2_XXS"}   # no plan at this size is squeezed harder than `low`
    assert M["front"]["blk.0.ffn_up.weight"] == M["back"]["blk.11.ffn_up.weight"] == "IQ2_XXS" and M["front"]["blk.11.ffn_up.weight"] == M["back"]["blk.0.ffn_up.weight"] != "IQ2_XXS"


def test_a_model_with_experts_gets_a_layout_that_shows_what_flipped_picks_cost(tmp_path):
    f = tmp_path / "p.tsv"
    f.write_text("".join(f"blk.{i}.ffn_up_exps.weight\t{t}\t{b}\t{1 / b}\n" for i in range(4) for t, b in (("IQ2_XXS", 26), ("Q8_0", 106))))
    assert set(make.mixed(make.price_table(str(f)), 200)["start"].values()) == {"Q8_0"}


def test_a_file_to_beat_must_be_of_this_model():
    ours = {f"blk.{i}.a.weight": ("BF16", 1, [64, 64]) for i in range(20)}
    assert make.not_of(ours, dict(list(ours.items())[1:])) is None   # another maker may leave a little out
    assert "no blk" in make.not_of(ours, dict(list(ours.items())[5:])) and "shape" in make.not_of(ours, {**ours, "blk.3.a.weight": ("Q4_K", 1, [64, 32])})
    with pytest.raises(SystemExit, match="one piece"):
        make.to_beat(["a-00001-of-00002.gguf"])


def test_how_far_the_tests_are(tmp_path):
    f = tmp_path / "sweep.log"
    assert make.sweep_progress(str(f)) == (0, 0, 0)
    f.write_text("part_sweep: 80/110 one|a|Q4_K: wiki 0.1 (15.7 s, 14.9 of them reading text), about 8 min left\npart_sweep: 81/110 one|b|Q4_K: wiki 0.1 (1 s, 1 of them reading text), about 95 min left\n")
    assert make.sweep_progress(str(f)) == (81, 110, 95) and make.hours(95) == "1 h 35 min"
    f.write_text("part_read: 12/110 one|a|Q4_K: wiki 0.1 code 0.2 (1.5 s, 1.4 of them reading text), about 3 min left\n")
    assert make.sweep_progress(str(f)) == (12, 110, 3)      # the fast reader's, or its hours are not told and not held to --max-hours


def test_a_card_reads_the_full_model_in_32_bits(tmp_path):
    from wicktrim.llama import Llama
    gb = 10**9
    assert make.fits_exact(1.5 * gb, [24 * gb]) and not make.fits_exact(9 * gb, [24 * gb])
    assert make.fits_exact(9 * gb, [48 * gb, 48 * gb]) and not make.fits_exact(20 * gb, [24 * gb] * 3)
    ll = Llama(str(tmp_path))
    assert ll.env("llama-perplexity")["GGML_CUDA_CUBLAS_COMPUTE_TYPE"] == ll.env()["GGML_CUDA_CUBLAS_COMPUTE_TYPE"] == "f32"
    assert "GGML_CUDA_CUBLAS_COMPUTE_TYPE" not in ll.env("llama-bench")


def test_the_program_has_no_way_past_the_checks(capsys):
    for more in ("--anyway", "--quick"):
        with pytest.raises(SystemExit):
            cli.main(["make", "a/b", "--size", "3", "--out", "x", more])
        assert "unrecognized" in capsys.readouterr().err


def test_nothing_that_calculates_prices_or_rounds_unasked_is_left():
    """Dec 24 2026: a plan needs every part tested alone at every size, a rounding needs a plan that beat the rivals' real files"""
    gone = ("plain_drift.py", "parts_drift.py", "plain_probe.py", "plain_probe.sh", "plain_correct.py", "plan_speed.py", "expert_stats.py", "plan_guard.py")
    assert not [f for f in gone if os.path.exists(os.path.join(core.FOLDER, f))]
    bad = []
    for r, ds, fs in os.walk(HERE):
        ds[:] = [d for d in ds if d not in (".git", "target", "__pycache__", "tests", ".venv", "build")]
        for f in fs:
            if f.endswith((".sh", ".py", ".rs")):
                t = open(os.path.join(r, f), encoding="utf-8").read()
                bad += [f"{f}: {w}" for w in re.findall(r"--override\b(?!-)|--anyway\b|--rehearse\b|--once\b|GATE_OVERRIDE|\bGO_ON\b|\b(?:" + "|".join(re.escape(x) for x in gone) + ")", t)]
                if re.search(r"(?:python[3]? |python\(|\$\w+/)\S*iq_round\.py[\"' ]", t) and "--gate" not in t:
                    bad.append(f"{f} rounds without the gate")
    assert not bad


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


def test_nothing_plans_from_calculated_prices():
    # Squeezing starts from complete tests. The scripts that planned, joined or published files without them must not come back.
    gone = re.compile(r"old_prices|rebuild_plans|casplan|glimplan|quant_many|forward_tune|on_measured_layers")
    for folder, _, names in os.walk(HERE):
        if os.path.relpath(folder, HERE).split(os.sep)[0] in ("src", "runs", "tools"):
            for n in names:
                if n.endswith((".py", ".sh")):
                    assert not gone.search(n + open(os.path.join(folder, n), encoding="utf-8").read()), n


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
    assert measure.verdict({**res, "medicine": {"WickTrim": R(0.12), "stock IQ3_XXS": R(0.09)}})[0] == "worse"   # one bad subject is enough
    word, why = measure.verdict({**res, "code": {"WickTrim": R(0.12), "stock IQ3_XXS": R(0.09)}})
    assert word == "worse" and any("on code" in w and "further" in w for w in why)


def test_files_to_beat_are_of_one_size(tmp_path):
    f = lambda n, k: ((tmp_path / n).write_bytes(b"0" * k), str(tmp_path / n))[1]
    assert make.to_beat([f("a.gguf", 1008), f("b.gguf", 1000)]) == 1000
    with pytest.raises(SystemExit, match="not the same size"):
        make.to_beat([f("a.gguf", 1000), f("b.gguf", 1020)])


def test_plain_text_stands_in_the_chat_turn():
    t, spans = text.blend([("<u>q<a>", "answer")], "0123456789" * 3, 40, piece=10, turn={"before": "<u>say<a>", "after": "</a>"})
    counted = "".join(t[a:b] for a, b, w in spans if w)
    assert t.startswith("<u>q<a>answer</a><u>say<a>") and "<" not in counted and counted.startswith("answer0123") and spans[-1][1] == len(t)


def test_the_file_to_beat_has_a_name_of_its_own():
    assert make.beat_name("x/other-IQ3_S.gguf", {}) == "other-IQ3_S"
    assert make.beat_name("WickTrim.gguf", {}) == "WickTrim (to beat)"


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


def row(repo, resolved=1, orders="Follow these phases"):
    call = lambda n: [{"function": {"name": "sh", "arguments": json.dumps({"command": f"ls {n}"})}}]
    M = [{"role": "system", "content": "SYSTEM", "tool_calls": None},
         {"role": "user", "content": f"<issue_description>\nIt breaks in {repo}.\n</issue_description>\n{orders}", "tool_calls": None}]
    for i in range(40):
        M += [{"role": "assistant", "content": f"## Phase {i}. RUNNING: tests\nI look at {repo} {i}." + "w" * 400, "tool_calls": call(i)}, {"role": "tool", "content": "o" * 9000, "tool_calls": None}]
    return {"repo": repo, "resolved": resolved, "trajectory": M, "tools": [{"type": "function", "function": {"name": "sh", "parameters": {"a": None}}}]}


def test_long_chats_share_no_project_and_none_of_their_orders(tmp_path):
    rows = [row(f"p{i}") for i in range(12)] + [row("p1"), row("bad", resolved=0), {**row("short"), "trajectory": row("short")["trajectory"][:6]}]
    p = text.long(str(tmp_path), get=lambda *x: rows)
    got = {s: json.load(open(f)) for s, f in p.items()}
    where = {s: {re.search(r"Fix this in (\w+)", c["messages"][0]["content"])[1] for c in L} for s, L in got.items()}
    assert sorted(x for w in where.values() for x in w) == sorted(f"p{i}" for i in range(12)) and [len(got[s]) for s in ("train", "valid", "test")] == [3, 3, 6]
    c = got["test"][0]
    said = json.dumps(c["messages"])
    assert "SYSTEM" not in said and "hases" not in said and "Phase" not in said and "[cut]" in said and "None" not in json.dumps(c["tools"]) and "null" not in json.dumps(c["tools"])
    assert c["messages"][-1]["role"] == "assistant" and '<tool_call>\n{"name": "sh", "arguments": {"command": "ls 0"}}' in c["messages"][1]["content"]
    assert 60_000 < sum(len(m["content"]) for m in c["messages"]) < 70_000


def test_a_model_that_reads_less_far_gets_shorter_pieces(tmp_path):
    assert make.reach((8192, 8), None) == make.reach((8192, 8), 40960) == (8192, 8) and make.reach((8192, 8), 2048) == (2048, 32)
    (tmp_path / "config.json").write_text('{"text_config": {"max_position_embeddings": 4096}}')
    assert make.longest(str(tmp_path)) == 4096


def test_chats_of_two_kinds_take_turns_by_their_length():
    a, b = [[("", "x" * 10)] for _ in range(4)], [[("", "y" * 30)] for _ in range(2)]
    assert "".join(c[0][1][0] for c in text.in_turn(a, b)) == "xyxxxy"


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
    second = "second round, from inside our own plan"
    assert [f"{100 * c.against(f'second-round-{m}.tsv', second, 'every part tested alone', [s])[0]:.1f}" for m, s in (("qwen3-0.6b", "2.80 bits"), ("granite-1b", "2.06 bits"), ("granite-1b", "2.50 bits"))] == ["-9.6", "-7.7", "-0.8"]
    small, ours = "small-files-qwen3-0.6b.tsv", "the program's plan"
    assert [f"{100 * c.against(small, ours, 'llama.cpp\'s own planner', [s])[0]:.1f}" for s in ("2.82 bits", "2.31 bits")] == ["-41.6", "-49.8"]
    assert [f"{100 * c.against(small, ours, 'every part at about the same size', [s])[0]:.1f}" for s in ("2.82 bits", "2.31 bits")] == ["-18.6", "-32.8"]


def test_no_test_of_a_part_is_missing_in_study_49():
    folder = os.path.join(HERE, "runs", "qwen06-program")
    with open(os.path.join(folder, "tests.tsv"), encoding="utf-8") as f:
        done = {tuple(line.split("\t")[:2]) for line in f}
    parts, types, texts = ({k[0].split("|")[1] for k in done}, {k[0].split("|")[2] for k in done}, {k[1] for k in done})
    assert (len(parts), len(types), texts, len(done)) == (197, 24, {"wiki", "code"}, 197 * 24 * 2)


def test_a_finished_file_says_what_it_is():
    dense = {"token_embd.weight": ("BF16", 0, [1000, 300000]), "blk.0.ffn_up.weight": ("BF16", 0, [1000, 300000])}
    assert make.called("Qwen3-0.6B", dense, {}, 367_800_000, "IQ4_XS") == "Wicked-Qwen3-0.6B-0.37GB-IQ4_XS.gguf"
    assert make.called("Tiny", dense, {}, 3_030_000_000, "Q4_K_M") == "Wicked-Tiny-0.6B-3.0GB-Q4_K_M.gguf"
    experts = {"blk.0.attn_q.weight": ("BF16", 0, [1000, 1_000_000]), "blk.0.ffn_up_exps.weight": ("BF16", 0, [1000, 1000, 32000])}
    c = {"text_config": {"num_experts": 64, "num_experts_per_tok": 4}}
    assert make.called("Big-33B", experts, c, 14.3e9, "MXFP4") == "Wicked-Big-33B-A3B-14.3GB-MXFP4.gguf"      # 1 + 32 * 4 / 64
    assert make.called("Big-33B-Instruct", experts, c, 14.3e9, "MXFP4") == "Wicked-Big-33B-A3B-Instruct-14.3GB-MXFP4.gguf"
    assert make.called("Big-33B-A3B", experts, c, 14.3e9, "MXFP4") == "Wicked-Big-33B-A3B-14.3GB-MXFP4.gguf"
    assert make.called("Big", experts, c, 14.3e9, "MXFP4") == "Wicked-Big-33B-A3B-14.3GB-MXFP4.gguf"


def test_a_volume_is_asked_and_not_only_counted(tmp_path, monkeypatch):
    from wicktrim import disk
    assert disk.takes(str(tmp_path), 1000) and not disk.takes(str(tmp_path), 10 ** 18) and not list(tmp_path.iterdir())
    answer = {"r": None}
    monkeypatch.setattr(disk.subprocess, "run", lambda *a, **k: answer["r"])
    for code, said, room in ((1, "fallocate failed: No space left on device", False), (1, "fallocate failed: Disk quota exceeded", False), (1, "Operation not supported", True), (0, "", True)):
        answer["r"] = type("R", (), {"returncode": code, "stderr": said})
        assert disk.takes(str(tmp_path), 1000) == room


def test_what_a_full_disk_may_have_cut_short_is_not_done(tmp_path, monkeypatch):
    from wicktrim import disk
    monkeypatch.setattr(disk, "takes", lambda *a: False)
    with pytest.raises(SystemExit, match="can't be trusted"):
        make.Steps(str(tmp_path), say=lambda *_: None)("importance matrix", [], [], lambda: None)
    monkeypatch.setattr(disk, "takes", lambda *a: True)
    s, ran = make.Steps(str(tmp_path), say=lambda *_: None), []
    s("importance matrix", [], [], lambda: ran.append(1))
    assert ran


def test_a_full_disk_is_named_as_the_reason_and_makes_room_for_it(tmp_path, monkeypatch, capsys):
    from wicktrim import cli, disk, make as program
    work = tmp_path / "work"
    kept = work / "gate" / "scores" / "judge-wiki" / "kld.tsv"
    for f in (kept, kept.with_name("base.kld"), work / "kld-test-wiki" / "base.kld.part"):
        f.parent.mkdir(parents=True, exist_ok=True), f.write_text("x")
    def fails(*a, **k): raise core.StepFailed("wicktrim: plan_gate.py stopped (exit 1)")
    monkeypatch.setattr(program, "make", fails)
    args = type("A", (), {"out": str(tmp_path), "progress": False})
    monkeypatch.setattr(disk, "takes", lambda *a: False)
    with pytest.raises(SystemExit, match="the disk is full.*\n.*plan_gate.py stopped"):
        cli.run(args, {})
    assert kept.exists() and not list(tmp_path.rglob("base.kld*"))
    monkeypatch.setattr(disk, "takes", lambda *a: True)
    with pytest.raises(core.StepFailed, match="^wicktrim: plan_gate"):
        cli.run(args, {})
