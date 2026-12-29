"""The measured sweep: every matrix alone at every size, counted from the files, and nothing goes on while one test is missing. No model and no
engine here: a made-up file, and scores worked out from known costs."""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "wicktrim", "scripts"))
import part_sweep as ps  # noqa: E402
import plain_plan  # noqa: E402

LAYERS = 4
KINDS = {"attn_q.weight": (1024, 1024), "attn_v.weight": (1024, 512), "ffn_down.weight": (4096, 1024), "ffn_up.weight": (1024, 4096)}


def model():
    T = {"token_embd.weight": (1024, 32000, 2, "BF16"), "output.weight": (1024, 32000, 2, "BF16"), "output_norm.weight": (1024, 1, 1, "F32"),
         "mtp.head.weight": (1024, 1024, 2, "BF16"), "odd.weight": (24, 100, 2, "BF16"), "ids": (1024, 1, 1, "I32")}
    for l in range(LAYERS):
        T.update({f"blk.{l}.{k}": (*v, 2, "BF16") for k, v in KINDS.items()})
        T[f"blk.{l}.attn_norm.weight"] = (1024, 1, 1, "F32")
        T[f"blk.{l}.loop_gate.weight"] = (1024, 2, 2, "BF16")   # tiny, and tested like the rest
    return T


def true_cost(n, t):
    m = ps.LAY.match(n)
    l, k = (int(m[1]), m[2]) if m else (0, n)
    hard = (30 if l == 2 else 1) * {"ffn_down.weight": 3, "attn_v.weight": 2}.get(k, 1)   # one layer far worse than its neighbours
    return hard * 1e-3 * 4 ** (4 - ps.bits(t)) if t != "BF16" else 1e-9


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    """a finished sweep's folder. sweep(leave_out, change) rewrites the scores"""
    T = model()
    monkeypatch.setattr(ps, "tensors", lambda p: T)
    monkeypatch.setattr(ps, "important", lambda p: {n for n in T if n != "token_embd.weight"} if p else set())
    (tmp_path / "config.json").write_text("{}")
    a = type("a", (), {"config": str(tmp_path / "config.json"), "eye": None, "eye_imatrix": None, "ref": "ref", "imatrix": "im", "dir": str(tmp_path), "also": "", "texts": [], "small": False, "squeezed_start": False, "prices": str(tmp_path / "prices.tsv"), "out": str(tmp_path / "prices.tsv"),
                       "lines": str(tmp_path / "plan.lines"), "mix": []})
    ps.cmd_arms(a)
    tests = [l.split("\t") for l in (tmp_path / "arms.tsv").read_text().splitlines()]

    def write(out=(), texts=ps.TEXTS, extra=""):
        with open(tmp_path / "sweep.tsv", "w") as f:
            f.write("(again)\twiki\t0\t0\n(again)\tcode\t0\t0\n")
            for k, n, t in tests:
                if k not in out and not n.startswith("mtp"):
                    f.writelines(f"{k}\t{x}\t{true_cost(n, t[1:])!r}\t0\n" for x in texts)
            f.write(extra)
        (tmp_path / "sweep.tsv.missing").write_text("mtp.head.weight\n")
    write()
    return T, a, tests, write


def stops(fn, a, capsys=None):
    with pytest.raises(SystemExit) as e:
        fn(a)
    assert e.value.code == ps.STOP
    return capsys.readouterr().out if capsys else ""


def real(a, factor=0.7, wrong=()):
    """score mixed plans as a real model would, and hold the prices against them"""
    T, P, _ = ps.own_prices(a)
    plans = {"flat": {n: "IQ3_XXS" for n in P}, "low": {n: "Q2_K" if n == "token_embd.weight" else "IQ2_XXS" for n in P}, "front": {n: "Q2_K" if n.startswith("blk.0") else "IQ4_XS" for n in P},
             "bad": {n: "Q2_K" if n.startswith("blk.2.") else "IQ4_XS" for n in P}}
    a.mix = []
    with open(os.path.join(a.dir, "mixes-scores.tsv"), "w") as f:
        for k, L in plans.items():
            v = factor * sum(true_cost(n, t) for n, t in L.items())
            f.writelines(f"{k}\t{x}\t{v * (30 if k in wrong else 1)}\t0\n" for x in ps.TEXTS)
            p = os.path.join(a.dir, k + ".lines")
            open(p, "w").write("".join(f"^{n}$={t}\n" for n, t in L.items()))
            a.mix.append(f"{k}={p}")


def test_every_matrix_is_tested_alone_at_every_size(sweep, capsys):
    T, a, tests, _ = sweep
    want = {(n, t) for n, (w, r, d, y) in T.items() if d > 1 and n != "odd.weight" for t in ps.TYPES.split() if n != "token_embd.weight" or t not in ps.NEEDS_IM}
    assert {(n, t[1:]) for _, n, t in tests} == want and len(tests) == len(want)
    ps.cmd_count(a)
    said = capsys.readouterr().out
    parts = 1 + 1 + LAYERS * (len(KINDS) + 1)
    assert f"list: {len(T)} tensors" in said and f"Tested at every size: {parts} of {parts} parts" in said and "MISSING" not in said
    assert "does not load it" in said and "fit no smaller type" in said and "whole numbers" in said and len(said) < 1500


def test_a_price_is_its_own_test_and_nothing_else(sweep):
    T, a, *_ = sweep
    ps.cmd_prices(a)
    _, P, full = ps.own_prices(a)
    assert all(v == pytest.approx(true_cost(n, t)) for n, o in P.items() for t, v in o.items()) and "mtp.head.weight" in full
    with pytest.raises(SystemExit):
        ps.foretold(P, {"token_embd.weight": "IQ2_XXS"})   # no price between or beyond the tested sizes


@pytest.mark.parametrize("how", ["one test", "one text", "not a number", "no scores"])
def test_one_missing_test_stops_everything(sweep, how, capsys):
    T, a, tests, write = sweep
    ps.cmd_prices(a); real(a); ps.cmd_check(a); ps.cmd_require(a)
    k = "one|blk.1.loop_gate.weight|Q4_K"
    if how == "one test":
        write(out=[k])
    elif how == "no scores":
        os.remove(os.path.join(a.dir, "sweep.tsv"))
    else:
        write(out=[k], extra=f"{k}\twiki\t0.1\t0\n" + (f"{k}\tcode\tnan\t0\n" if how == "not a number" else ""))
    capsys.readouterr()
    for fn in (ps.cmd_count, ps.cmd_prices, ps.cmd_check, ps.cmd_require, ps.cmd_cover):
        said = stops(fn, a, capsys)
        assert "MISSING" in said and (how == "no scores" or "blk.1.loop_gate.weight (Q4_K)" in said)
    with pytest.raises(SystemExit) as e:
        plain_plan.main(["--ref", "ref", "--imatrix", "im", "--sweep", a.dir, "--prices", a.prices, "--budget-bytes", "10000000000", "--out", os.path.join(a.dir, "types.txt")])
    assert e.value.code == ps.STOP and not os.path.exists(os.path.join(a.dir, "types.txt"))


@pytest.mark.parametrize("gone", [*ps.TEXTS, "yours"])
def test_a_whole_text_missing_stops_everything(sweep, gone, capsys):
    """found by the repository's owner: every test there, but none of them on one text, used to count as tested. The scores can't say what is missing from all of them"""
    T, a, tests, write = sweep
    a.texts = ["yours"]; ps.cmd_arms(a)
    texts = (*ps.TEXTS, "yours")
    write(texts=texts); ps.cmd_prices(a); real(a)
    capsys.readouterr()
    write(texts=[x for x in texts if x != gone])
    for fn in (ps.cmd_count, ps.cmd_prices, ps.cmd_check, ps.cmd_require, ps.cmd_cover):
        said = stops(fn, a, capsys)
        assert f"MISSING TEXT: no scores at all on {gone}" in said and "Tested at every size: 0 of" in said
    with pytest.raises(SystemExit) as e:
        plain_plan.main(["--ref", "ref", "--imatrix", "im", "--sweep", a.dir, "--prices", a.prices, "--budget-bytes", "10000000000", "--out", os.path.join(a.dir, "types.txt")])
    assert e.value.code == ps.STOP and not os.path.exists(os.path.join(a.dir, "types.txt"))
    if gone != "yours":   # a list of texts that leaves one out, or no list, makes no difference
        for listed in ({"also": [], "texts": []}, {"also": []}):
            with open(os.path.join(a.dir, "sweep.json"), "w") as f:
                json.dump(listed, f)
            assert f"no scores at all on {gone}" in stops(ps.cmd_count, a, capsys)
        os.remove(os.path.join(a.dir, "sweep.json"))
        assert f"no scores at all on {gone}" in stops(ps.cmd_count, a, capsys)


def test_whole_plans_need_every_text_too(sweep):
    _, a, *_ = sweep
    ps.cmd_prices(a); real(a)
    p = os.path.join(a.dir, "mixes-scores.tsv")
    s = open(p).readlines()
    open(p, "w").writelines(x for x in s if "\tcode\t" not in x)
    with pytest.raises(SystemExit, match="no score for"):
        ps.cmd_check(a)


def test_a_cheaper_sweep_can_not_be_asked_for(sweep, monkeypatch):
    _, a, tests, _ = sweep
    for more in (["--once"], ["--each"], ["--types", "Q4_K"], ["--cut", "1"]):
        monkeypatch.setattr(sys, "argv", ["part_sweep.py", "arms", "--ref", "r", "--imatrix", "i", "--dir", a.dir, "--config", a.config, *more])
        with pytest.raises(SystemExit) as e:
            ps.main()
        assert e.value.code == 2
    a.imatrix = ""
    stops(ps.cmd_arms, a)
    a.imatrix, a.also = "im", "NVFP4"   # sizes can only be added, and then they are wanted for every part
    ps.cmd_arms(a)
    stops(ps.cmd_count, a)


def test_an_edited_or_older_table_is_refused(sweep):
    _, a, _, write = sweep
    ps.cmd_prices(a); real(a); ps.cmd_check(a); ps.cmd_require(a)
    s = open(a.prices).read()
    open(a.prices, "w").write(s.replace("\tQ4_K\t", "\tQ4_0\t", 1))
    stops(ps.cmd_require, a)
    open(a.prices, "w").write(s)
    ps.cmd_require(a)


def test_the_summed_prices_are_held_against_real_plans(sweep, capsys):
    _, a, *_ = sweep
    ps.cmd_prices(a)
    assert "never held" in stops(ps.cmd_require, a, capsys)
    real(a, wrong=("bad",))
    assert "foretold" in stops(ps.cmd_check, a, capsys)
    stops(ps.cmd_require, a)   # a failed check stays failed
    real(a); ps.cmd_check(a); ps.cmd_require(a)
    assert json.load(open(os.path.join(a.dir, "check.json")))["factors"][0] == pytest.approx(0.7, rel=0.01)


def tilted(a, tilt, code=None):
    """whole plans in which the first half of the layers costs `tilt` times what its parts said"""
    P = ps.own_prices(a)[1]
    first, a.mix = ps.front(P), []
    plans = {"flat": lambda n: "IQ3_XXS", "low": lambda n: "Q2_K", "front": lambda n: "Q2_K" if n in first else "IQ4_XS", "back": lambda n: "IQ4_XS" if n in first else "Q2_K"}
    with open(os.path.join(a.dir, "mixes-scores.tsv"), "w") as f:
        for k, t in plans.items():
            for x in ps.TEXTS:
                by = code if x == "code" and code else tilt
                f.write(f"{k}\t{x}\t{sum(true_cost(n, t(n)) * (by if n in first else 1) for n in P)}\t0\n")
            p = os.path.join(a.dir, k + ".lines")
            open(p, "w").write("".join(f"^{n}$={t(n)}\n" for n in P))
            a.mix.append(f"{k}={p}")


def test_layers_priced_too_far_apart(sweep, capsys):
    """up to 1.5 times: fine. Up to 2: a second table with that put right, and two plans. Past 2, on any one text: no plan"""
    _, a, *_ = sweep
    ps.cmd_prices(a)
    second = a.prices + ".righted"
    tilted(a, 1.4); ps.cmd_check(a)
    assert not os.path.exists(second)
    tilted(a, 1.8); ps.cmd_check(a)
    assert "two plans will be made" in capsys.readouterr().out and os.path.exists(second)
    P, first = ps.own_prices(a)[1], ps.front(ps.own_prices(a)[1])
    one, a.prices = a.prices, second
    Q = ps.checked(a)[1]
    r = lambda n: Q[n]["Q4_K"] / P[n]["Q4_K"]
    assert all(r(n) == pytest.approx(1.8 if n in first else 1) for n in P)
    s = open(second).read(); open(second, "w").write(s.replace("\tQ4_K\t", "\tQ4_0\t", 1))
    stops(ps.cmd_require, a)
    a.prices = one
    tilted(a, 1.0, code=2.3)
    assert "2.30 times apart" in stops(ps.cmd_check, a, capsys) and not os.path.exists(second)
    stops(ps.cmd_require, a)


def test_the_whole_model_decides_between_the_plans(sweep, capsys):
    _, a, *_ = sweep
    ps.cmd_prices(a); tilted(a, 1.8); ps.cmd_check(a)
    P = ps.own_prices(a)[1]
    kinds, a.mix, one = {"plan-1": "IQ3_XXS", "plan-2": "Q3_K"}, [], a.prices
    for k, t in kinds.items():
        p = os.path.join(a.dir, k + ".lines")
        open(p, "w").write("".join(f"^{n}$={t}\n" for n in P))
        a.mix.append(f"{k}={p}")

    def measured(**factor):
        with open(os.path.join(a.dir, "plans-scores.tsv"), "w") as f:
            f.writelines(f"{k}\t{x}\t{factor[k[-1] and 'p' + k[-1]] * sum(true_cost(n, t) for n in P)}\t0\n" for k, t in kinds.items() for x in ps.TEXTS)
        a.prices = [one, one + ".righted"]
    chosen = lambda: json.load(open(os.path.join(a.dir, "chosen.json")))
    measured(p1=1.3, p2=1.3); ps.cmd_choose(a)
    assert chosen()["plan"] == "plan-2" and chosen()["prices"].endswith(".righted")
    measured(p1=1.3, p2=9); ps.cmd_choose(a)
    assert chosen()["plan"] == "plan-1" and "plan-2 was foretold" in chosen()["why"][0]
    measured(p1=9, p2=9)
    assert "does not bear out" in stops(ps.cmd_choose, a, capsys) and chosen()["plan"] is None


def test_the_two_readers_must_agree(sweep, capsys):
    _, a, tests, _ = sweep
    def again(f):
        with open(os.path.join(a.dir, "agree.tsv"), "w") as o:
            o.writelines(f"{k}\t{x}\t{true_cost(n, t[1:]) * f}\t0\n" for k, n, t in tests[:8] if not n.startswith("mtp") for x in ps.TEXTS)
    again(1.05); ps.cmd_agree(a)
    again(1.3)
    assert "APART" in stops(ps.cmd_agree, a, capsys)
    again(1); p = os.path.join(a.dir, "agree.tsv")
    s = open(p).readlines()
    open(p, "w").writelines(x for x in s if "\tcode\t" not in x)
    assert "every test on code" in stops(ps.cmd_agree, a, capsys)
    open(p, "w").close()
    stops(ps.cmd_agree, a)


def test_a_plan_from_half_the_text_is_tried_on_the_other(sweep):
    _, a, tests, _ = sweep
    budget = 40_000_000
    assert plain_plan.halves_apart(a, budget) is None
    def pieces(f):
        with open(os.path.join(a.dir, "sweep.tsv.pieces"), "w") as o:
            o.writelines(f"{k}\t{x}\t" + " ".join(repr(true_cost(n, t[1:]) / 4 * f(n, i)) for i in range(4)) + "\t0.1\n" for k, n, t in tests for x in ps.TEXTS)
    pieces(lambda n, i: 1)
    assert plain_plan.halves_apart(a, budget) == pytest.approx(0)
    pieces(lambda n, i: 50 if i % 2 == ("attn" in n) else 1)
    assert plain_plan.halves_apart(a, budget) > 0.2


def test_an_error_counted_again_in_every_part_stops_it(sweep, capsys):
    _, a, *_ = sweep
    ps.cmd_prices(a); real(a, factor=0.3)
    assert "counted again" in stops(ps.cmd_check, a, capsys)


def test_every_text_counts_the_same(sweep):
    """wiki errors ten times those of code, and other matrices that matter: neither text may decide alone"""
    S = {"a": {"wiki": (10.0, 0), "code": (0.1, 0)}, "b": {"wiki": (1.0, 0), "code": (1.0, 0)}}
    P = ps.prices({"a": ("a", "Q4_K"), "b": ("b", "Q4_K")}, S)
    assert P["a"]["Q4_K"] == pytest.approx(P["b"]["Q4_K"])


def test_a_model_with_experts_pays_for_flipped_picks_once(sweep, monkeypatch, capsys):
    T, a, *_ = sweep
    ps.cmd_prices(a); real(a)
    P = ps.own_prices(a)[1]
    top = {n: max(o, key=ps.bits) for n, o in P.items()}
    p = os.path.join(a.dir, "start.lines")
    open(p, "w").write("".join(f"^{n}$={t}\n" for n, t in top.items()))
    a.mix.append(f"start={p}")
    f = os.path.join(a.dir, "mixes-scores.tsv")
    rows = [l.split("\t") for l in open(f)]
    with open(f, "w") as o:
        o.writelines(f"{k}\t{x}\t{float(v) + 5}\t0\n" for k, _, v, _ in rows for x in ps.TEXTS)
        o.writelines(f"start\t{x}\t{ps.foretold(P, top) + 5}\t0\n" for x in ps.TEXTS)
    ps.cmd_check(a)
    d = json.load(open(os.path.join(a.dir, "check.json")))
    assert d["once"] == pytest.approx(5) and d["factors"][0] == pytest.approx(0.7, rel=0.01)


def test_the_planner_plans_from_a_complete_sweep(sweep):
    T, a, *_ = sweep
    ps.cmd_prices(a); real(a); ps.cmd_check(a)
    out = os.path.join(a.dir, "types.txt")
    size = lambda t: sum(ps.nbytes(w, r, t) for w, r, d, _ in T.values() if d > 1)
    plain_plan.main(["--ref", "ref", "--imatrix", "im", "--sweep", a.dir, "--prices", a.prices, "--budget-bytes", str(size("Q4_K")), "--out", out])
    a.lines = out
    ps.cmd_cover(a)
    L = ps.read_lines(out)
    assert L["mtp.head.weight"] == "BF16" and ps.bits(L["blk.2.ffn_down.weight"]) >= ps.bits(L["blk.1.ffn_down.weight"])


def test_a_plan_that_leaves_a_matrix_out_or_squeezes_an_untested_one_is_stopped(sweep, capsys):
    T, a, *_ = sweep
    ps.cmd_prices(a); real(a); ps.cmd_check(a)
    good = {n: "Q4_K" for n in ps.own_prices(a)[1]} | {"mtp.head.weight": "BF16", "odd.weight": "BF16"}
    write = lambda L: open(a.lines, "w").write("".join(f"^{n}$={t}\n" for n, t in L.items()))
    write(good)
    ps.cmd_cover(a)
    for L, why in (({n: t for n, t in good.items() if n != "output.weight"}, "leaves out"), ({**good, "blk.99.attn_q.weight": "Q4_K"}, "doesn't have"), ({**good, "mtp.head.weight": "Q8_0"}, "not tested"),
                   ({**good, "blk.0.attn_q.weight": "NVFP4"}, "never tested at"), ({n: t for n, t in good.items() if n != "mtp.head.weight"}, "full size too")):
        write(L)
        assert why in stops(ps.cmd_cover, a, capsys)


def test_a_plan_squeezed_harder_than_the_check_went_is_stopped(sweep, capsys):
    _, a, *_ = sweep
    ps.cmd_prices(a); real(a); ps.cmd_check(a)
    p = os.path.join(a.dir, "check.json")
    d = json.load(open(p)); d["far"] = 1e-6; json.dump(d, open(p, "w"))
    open(a.lines, "w").write("".join(f"^{n}$=Q4_K\n" for n in ps.own_prices(a)[1]) + "^mtp.head.weight$=BF16\n^odd.weight$=BF16\n")
    assert "only held" in stops(ps.cmd_cover, a, capsys)
    assert math.isfinite(d["far"])


def test_a_plan_that_would_lose_one_text_gives_that_text_more_bytes():
    """the mean is best with every byte in `a`, and then `pictures` loses to the rival"""
    size = {"Q4_K": 100, "Q8_0": 200}
    B = {"wiki": {"a": {"Q4_K": 1.0, "Q8_0": 0.1}, "b": {"Q4_K": 0.0, "Q8_0": 0.0}}, "pictures": {"a": {"Q4_K": 0.5, "Q8_0": 0.4}, "b": {"Q4_K": 0.6, "Q8_0": 0.1}}}
    err = {n: {t: (size[t], sum(B[x][n][t] for x in B) / 2) for t in size} for n in "ab"}
    W = dict.fromkeys(B, 1.0)
    picked = lambda parts: {p["name"]: p["ladder"][p["pick"]]["type"] for p in parts}
    assert picked(plain_plan.plan(err, 300)[0]) == {"a": "Q8_0", "b": "Q4_K"}
    parts, used, share = plain_plan.ahead_everywhere(err, 300, B, W, {"wiki": 1.5, "pictures": 0.8})
    assert picked(parts) == {"a": "Q4_K", "b": "Q8_0"} and used == 300
    assert share["wiki"] == pytest.approx(1 / 1.5) and share["pictures"] == pytest.approx(0.75)
    # far ahead everywhere already: the plan stays the one with the lowest sum
    parts, _, share = plain_plan.ahead_everywhere(err, 300, B, W, {"wiki": 9.0, "pictures": 9.0})
    assert picked(parts) == {"a": "Q8_0", "b": "Q4_K"}


def test_a_rival_is_read_as_a_layout_if_its_types_were_tested(sweep, monkeypatch, capsys):
    T, a, *_ = sweep
    held = {n: (w, r, d, "Q4_K" if d > 1 and not n.startswith(("mtp", "odd")) else "BF16") for n, (w, r, d, _) in T.items()}
    real_tensors = ps.tensors
    monkeypatch.setattr(ps, "tensors", lambda p: {"good": held, "odd": {**held, "blk.1.ffn_down.weight": (*held["blk.1.ffn_down.weight"][:3], "NVFP4")}}.get(p) or real_tensors(p))
    a.rival = [["theirs", "good"], ["other", "odd"]]
    ps.cmd_rivals(a)
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(a.dir, "rivals.tsv"))]
    assert {r[0] for r in rows} == {"theirs"} and ["theirs", "blk.1.ffn_down.weight", "@Q4_K"] in rows
    assert "blk.1.ffn_down.weight at NVFP4 is not among the tests" in capsys.readouterr().out


def test_the_bar_is_the_closest_rival_on_each_text(tmp_path):
    p = tmp_path / "rivals-scores.tsv"
    p.write_text("(again)\twiki\t0.1\t0\n(again)\tcode\t0\t0\n" + "".join(f"{n}\t{t}\t{v}\t0\n" for n, t, v in [("a", "wiki", 0.5), ("a", "code", 0.9), ("b", "wiki", 0.7), ("b", "code", 0.3)]))
    assert plain_plan.closest(str(p), ["wiki", "code"]) == {"wiki": pytest.approx(0.4), "code": pytest.approx(0.3)}
    with pytest.raises(SystemExit, match="no score for a on math"):
        plain_plan.closest(str(p), ["math"])


def pieces(v, by=(0.2, 0.3, 0.5)):
    return {x: [v * p for p in by] for x in ps.TEXTS}


def test_the_second_round_tries_only_close_calls():
    size = {(n, t): b for n in "ab" for t, b in (("Q2_K", 2), ("IQ3_S", 3), ("Q4_K", 4), ("Q5_K", 5), ("Q6_K", 6), ("Q8_0", 8))}
    close = {"Q2_K": 4.0, "IQ3_S": 3.0, "Q4_K": 2.0, "Q5_K": 1.0, "Q6_K": 0.5, "Q8_0": 0.4}   # each size is about worth its bytes
    P = {"a": close, "b": {"Q2_K": 900.0, "IQ3_S": 800.0, "Q4_K": 0.02, "Q5_K": 0.019, "Q6_K": 0.018, "Q8_0": 0.017}}
    got = ps.in_doubt(P, {"a": "Q4_K", "b": "Q4_K"}, size)
    assert got == {"a": ["Q2_K", "IQ3_S", "Q5_K", "Q6_K"]}


def test_a_plan_in_which_everything_costs_the_same_factor_more_teaches_nothing():
    alone = {(n, "Q4_K"): pieces(v) for n, v in (("a", -3.0), ("b", -1.0), ("c", 0.4))}
    _, scale, true = ps.in_place(dict.fromkeys(alone, 5.0), alone, {k: {x: [1.7 * p for p in v] for x, v in d.items()} for k, d in alone.items()})
    assert scale == pytest.approx(1.7) and true == pytest.approx(0)


def test_a_difference_the_pieces_do_not_agree_on_is_not_believed():
    keys = [(f"p{i}", "Q4_K") for i in range(40)]
    alone = {k: pieces(-1.0) for k in keys}
    def inside(noise, real):   # the two rounds differ: truly, or only by the luck of the pieces
        return {k: {x: [p + real * (-1) ** i / 3 + noise * q * (-1) ** (i // 2) for p, q in zip(v, (1, -1, 0.5))] for x, v in alone[k].items()} for i, k in enumerate(keys)}
    price = dict.fromkeys(keys, 7.0)
    sure = ps.in_place(price, alone, inside(0.01, 0.3))[0]
    luck = ps.in_place(price, alone, inside(3.0, 0.0))[0]
    assert min(sure.values()) > 0.9 and max(luck.values()) < 0.5


def test_the_second_round_changes_the_plan_only_where_it_disagrees(sweep, capsys):
    T, a, tests, _ = sweep
    ps.cmd_prices(a); real(a); ps.cmd_check(a)
    put = lambda f, rows: open(os.path.join(a.dir, f), "w").writelines(f"{k}\t{x}\t" + " ".join(map(repr, v[x])) + "\t0.1\n" for k, v in rows.items() for x in ps.TEXTS)
    put("sweep.tsv.pieces", {k: pieces(true_cost(n, t[1:])) for k, n, t in tests if not n.startswith("mtp")})
    size = sum(ps.nbytes(w, r, "IQ3_S") for w, r, d, _ in T.values() if d > 1 and w % 256 == 0)
    run = lambda *more: plain_plan.main(["--ref", "ref", "--imatrix", "im", "--sweep", a.dir, "--prices", a.prices, "--budget-bytes", str(size), "--out", out, *more])
    first = out = os.path.join(a.dir, "types-1.txt")
    run(); L = ps.read_lines(out)
    a.lines = out
    ps.cmd_near(a)
    arms = {}
    for l in open(os.path.join(a.dir, "near.tsv")):
        k, n, t = l.rstrip("\n").split("\t"); arms.setdefault(k, {})[n] = t[1:]
    assert arms.pop(ps.ASIS) == {n: t for n, t in L.items() if t not in ("F32", "BF16")}
    assert arms and all(sum(L[n] != t for n, t in x.items()) == 1 and "mtp.head.weight" not in x for x in arms.values())   # whole plans, one part moved
    put("plans-scores.tsv.pieces", {"plan-1": pieces(5.0)})
    kept = os.path.join(a.dir, "near-scores.tsv"); open(kept, "w").close()
    ps.cmd_near(a); assert os.path.exists(kept)   # the same plan: what is read already counts
    other = "".join(f"^{n}$={'Q8_0' if n == 'output.weight' else t}\n" for n, t in L.items())
    a.lines = os.path.join(a.dir, "other.txt"); open(a.lines, "w").write(other)
    ps.cmd_near(a); assert not os.path.exists(kept)   # another plan: it does not
    a.lines = first; ps.cmd_near(a)
    # the same story inside the plan, 0.6 times as dear: the same plan again
    asis = {ps.ASIS: pieces(5.0)}
    worth = lambda x, more=lambda n: 1: pieces(5.0 + 0.6 * sum((true_cost(n, t) - true_cost(n, L[n])) * more(n) for n, t in x.items() if L[n] != t))
    put("near-scores.tsv.pieces", asis | {k: worth(x) for k, x in arms.items()})
    out = os.path.join(a.dir, "types-second.txt")
    run("--from", first)
    assert ps.read_lines(out) == L and "0.60 times as much inside the plan" in capsys.readouterr().out
    # one part turns out far dearer inside the plan: it gets more bits
    dear = next(k for k, x in arms.items() if ps.bits(next(t for n, t in x.items() if t != L[n])) > ps.bits(L[k.split("|")[1]])).split("|")[1]
    put("near-scores.tsv.pieces", asis | {k: worth(x, lambda n: 12 if n == dear else 1) for k, x in arms.items()})
    run("--from", first)
    assert ps.bits(ps.read_lines(out)[dear]) > ps.bits(L[dear])
    put("near-scores.tsv.pieces", asis | {k: {x: v for x, v in worth(x_).items()} for k, x_ in arms.items()})
    s = open(os.path.join(a.dir, "near-scores.tsv.pieces")).readlines()
    open(os.path.join(a.dir, "near-scores.tsv.pieces"), "w").writelines(l for l in s if "\tcode\t" not in l)
    with pytest.raises(SystemExit) as e:
        run("--from", first)
    assert e.value.code == ps.STOP and "not complete" in capsys.readouterr().out
    put("near-scores.tsv.pieces", {ps.ASIS: pieces(5.7)} | {k: worth(x) for k, x in arms.items()})   # its reader doesn't read the plan as llama.cpp does
    with pytest.raises(SystemExit) as e:
        run("--from", first)
    assert e.value.code == ps.STOP and "second round's reader" in capsys.readouterr().out


def test_under_three_bits_a_plan_must_beat_the_files_of_its_size_where_the_parts_do_not_add_up(sweep, capsys):
    _, a, *_ = sweep
    ps.cmd_prices(a); tilted(a, 1.0, code=2.3)
    a.small = False
    assert "2.30 times apart" in stops(ps.cmd_check, a, capsys)
    a.small = True
    ps.cmd_check(a)
    d = json.load(open(os.path.join(a.dir, "check.json")))
    assert not d["why"] and "2.30 times apart" in d["doubts"][0] and "the parts add up" not in capsys.readouterr().out
    P, p = ps.checked(a)[1], os.path.join(a.dir, "plan-1.lines")
    open(p, "w").write("".join(f"^{n}$=IQ3_XXS\n" for n in P))
    a.mix, one, cost = [f"plan-1={p}"], a.prices, sum(true_cost(n, "IQ3_XXS") for n in P)

    def measured(plan, *rivals):
        a.prices = [one]
        for f, rows in (("plans-scores.tsv", [("plan-1", plan)]), ("rivals-scores.tsv", [(f"file {i}", v) for i, v in enumerate(rivals)])):
            with open(os.path.join(a.dir, f), "w") as o:
                o.writelines(f"{n}\t{x}\t{v * cost}\t0\n" for n, v in rows for x in ps.TEXTS)
    chosen = lambda: json.load(open(os.path.join(a.dir, "chosen.json")))["plan"]
    measured(5, 6, 7); ps.cmd_choose(a)   # far over its forecast, and still the closest file there is
    assert chosen() == "plan-1"
    measured(5, 6, 4)
    assert "file 1 only" in stops(ps.cmd_choose, a, capsys) and chosen() is None
    measured(1)
    assert "no file of its size" in stops(ps.cmd_choose, a, capsys)


def test_a_small_file_whose_parts_add_up_is_judged_like_any_other(sweep, capsys):
    _, a, *_ = sweep
    a.small = True
    ps.cmd_prices(a); real(a); ps.cmd_check(a)
    assert not json.load(open(os.path.join(a.dir, "check.json")))["doubts"] and "the parts add up" in capsys.readouterr().out


def test_a_squeezed_start(sweep, capsys):
    """--ref is a finished file: nothing is planned from it unless that was asked for, and it can't say what a size as fine as its own costs"""
    T, a, tests, write = sweep
    for n, (w, r, d, ty) in list(T.items()):
        if ty == "BF16" and w % 256 == 0:
            T[n] = (w, r, d, "Q6_K" if n.endswith("ffn_down.weight") else "Q5_K")
    assert "say --squeezed-start" in stops(ps.cmd_arms, a, capsys)
    a.squeezed_start = True
    ps.cmd_arms(a)
    assert sorted(l.split("\t") for l in open(os.path.join(a.dir, "arms.tsv")).read().splitlines()) == sorted(tests)   # the same tests as from full weights
    # what the reader finds: as fine as the start or finer, a size looks free. And the engine's own rounding is in every test, by part
    rough = {n: ps.ROUGH[T[n][3]] if T[n][3] in ps.ROUGH else 0 for n in T}
    floor = {n: 0.001 * i for i, n in enumerate(T)}
    with open(os.path.join(a.dir, "sweep.tsv"), "w") as f:
        for k, n, t in tests:
            t = t.strip()[1:]
            if not n.startswith("mtp"):
                f.writelines(f"{k}\t{x}\t{floor[n] + (0 if ps.ROUGH[t] <= 1.02 * rough[n] else 5 * ps.ROUGH[t])!r}\t0\n" for x in ps.TEXTS)
    capsys.readouterr()
    T2, _, full, _ = ps.complete(a)
    assert "It can't show what those cost" in capsys.readouterr().out
    ps.cmd_prices(a)
    P = ps.own_prices(a)[1]
    for n, o in P.items():
        assert all(abs(v / o["Q4_K"] * ps.ROUGH["Q4_K"] / ps.ROUGH[t] - 1) < 1e-6 for t, v in o.items() if "Q4_K" in o), n
    assert T2["mtp.head.weight"][3] == "BF16" and "mtp.head.weight" in full   # not tested, so it stays full in the finished file, and its bytes count as that
    B = ps.by_text(a, P)
    assert all(abs(B["wiki"]["blk.0.attn_q.weight"][t] / P["blk.0.attn_q.weight"][t] - 1) < 1e-6 for t in P["blk.0.attn_q.weight"])
    T["output.weight"] = (*T["output.weight"][:3], "MYSTERY")
    ps.BLOCK["MYSTERY"] = (32, 20)
    try:
        assert "nothing is known about how finely MYSTERY rounds" in stops(ps.complete, a, capsys)
    finally:
        del ps.BLOCK["MYSTERY"]


def test_a_full_start_that_was_called_squeezed(sweep, capsys):
    T, a, _, _ = sweep
    a.squeezed_start = True
    assert "holds full numbers" in stops(ps.cmd_arms, a, capsys)


def test_every_size_has_its_rounding_error():
    assert set(ps.TYPES.split()) <= set(ps.ROUGH) and set(ps.ROUGH) <= set(ps.BLOCK)
