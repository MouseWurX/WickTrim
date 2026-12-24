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
    a = type("a", (), {"ref": "ref", "imatrix": "im", "dir": str(tmp_path), "also": "", "prices": str(tmp_path / "prices.tsv"), "out": str(tmp_path / "prices.tsv"),
                       "lines": str(tmp_path / "plan.lines"), "mix": []})
    ps.cmd_arms(a)
    tests = [l.split("\t") for l in (tmp_path / "arms.tsv").read_text().splitlines()]

    def write(out=(), texts=("wiki", "code"), extra=""):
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
            f.write(f"{k}\twiki\t{v * (30 if k in wrong else 1)}\t0\n")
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


def test_a_cheaper_sweep_can_not_be_asked_for(sweep, monkeypatch):
    _, a, tests, _ = sweep
    for more in (["--once"], ["--each"], ["--types", "Q4_K"], ["--cut", "1"]):
        monkeypatch.setattr(sys, "argv", ["part_sweep.py", "arms", "--ref", "r", "--imatrix", "i", "--dir", a.dir, *more])
        with pytest.raises(SystemExit) as e:
            ps.main()
        assert e.value.code == 2
    a.imatrix = ""
    stops(ps.cmd_arms, a)
    a.imatrix, a.also = "im", "IQ1_M"   # sizes can only be added, and then they are wanted for every part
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
    assert json.load(open(os.path.join(a.dir, "check.json")))["factor"] == pytest.approx(0.7, rel=0.01)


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
        o.writelines(f"{k}\t{x}\t{float(v) + 5}\t0\n" for k, _, v, _ in rows for x in ("wiki", "code"))
        o.writelines(f"start\t{x}\t{ps.foretold(P, top) + 5}\t0\n" for x in ("wiki", "code"))
    ps.cmd_check(a)
    d = json.load(open(os.path.join(a.dir, "check.json")))
    assert d["once"] == pytest.approx(5) and d["factor"] == pytest.approx(0.7, rel=0.01)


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
                   ({**good, "blk.0.attn_q.weight": "IQ1_M"}, "never tested at"), ({n: t for n, t in good.items() if n != "mtp.head.weight"}, "full size too")):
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
