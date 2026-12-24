"""The measured sweep: every tensor of a file gets a test or a stated reason, the prices are what was measured, and prices that don't add up to
real plans are refused. No model and no engine here: a made-up file, and scores worked out from known costs."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "wicktrim", "scripts"))
import part_sweep as ps  # noqa: E402

LAYERS = 9
KINDS = {"attn_q.weight": (1024, 1024), "attn_v.weight": (1024, 512), "ffn_down.weight": (4096, 1024), "ffn_up.weight": (1024, 4096)}


def model():
    T = {"token_embd.weight": (1024, 32000, 2, "BF16"), "output.weight": (1024, 32000, 2, "BF16"), "output_norm.weight": (1024, 1, 1, "F32"),
         "mtp.head.weight": (1024, 1024, 2, "BF16"), "odd.weight": (24, 100, 2, "BF16"), "vision.table": (1024, 64, 2, "Q8_0")}
    for l in range(LAYERS):
        T.update({f"blk.{l}.{k}": (*v, 2, "BF16") for k, v in KINDS.items()})
        T[f"blk.{l}.attn_norm.weight"] = (1024, 1, 1, "F32")
        T[f"blk.{l}.loop_gate.weight"] = (1024, 2, 2, "BF16")
        T[f"blk.{l}.attn_q.bias"] = (1024, 1, 1, "BF16")
    return T


def true_cost(n, t):
    m = ps.LAY.match(n)
    l, k = (int(m[1]), m[2]) if m else (0, n)
    hard = (30 if l == 4 else 1) * {"ffn_down.weight": 3, "attn_v.weight": 2}.get(k, 1)   # one layer far worse than its neighbours
    return hard * 1e-3 * 4 ** (4 - ps.bits(t)) if t != "BF16" else 1e-9


def sweep(T, **how):
    arms, notes, cuts = ps.lay_out(T, ps.TYPES.split(), {n for n in T if n != "token_embd.weight"}, **how)
    S = {n: {"wiki": (sum(true_cost(x, t) for x, t in items if not x.startswith("mtp")), 0.0)} for n, items in arms}
    return {"arms": dict(arms), "notes": notes, "cuts": cuts}, {n: s for n, s in S.items() if "mtp." not in n}


@pytest.mark.parametrize("how", [{}, {"once": True}, {"each": True}])
def test_every_tensor_is_measured_or_has_a_reason(how):
    T = model()
    D, S = sweep(T, **how)
    P, none = ps.prices(T, D, S, {}, missing=["mtp.head.weight"])
    assert [n for n in T if n not in P and n not in none and n not in D["notes"]] == []
    assert "drafter" in none["mtp.head.weight"] and "Q8_0" in D["notes"]["vision.table"]
    assert "fit no smaller type" in D["notes"]["odd.weight"] and "IQ2_XXS" in D["notes"]["token_embd.weight"]
    assert "IQ2_XXS" not in P["token_embd.weight"] and set(ps.TYPES.split()) == set(P["output.weight"])
    # a layer that is far worse than its neighbours is found, inside its third
    q = lambda l: sum(P[f"blk.{l}.{k}"]["IQ3_XXS"] for k in KINDS)
    assert q(4) == pytest.approx(sum(true_cost(f"blk.4.{k}", "IQ3_XXS") for k in KINDS), rel=0.01) and q(4) > 20 * q(3)


def test_once_tests_every_matrix_alone_and_shares_each_kind_by_it():
    T = model()
    D, S = sweep(T, once=True)
    alone = [n.split("|")[1] for n in D["arms"] if n.startswith("one|")]
    assert len(alone) == len(set(alone)) and {f"blk.{l}.{k}" for l in range(LAYERS) for k in KINDS} <= set(alone)
    assert not any(n.startswith("layer|") for n in D["arms"])
    P, _ = ps.prices(T, D, S, {}, missing=["mtp.head.weight"])
    for t in ("IQ2_XXS", "IQ3_XXS", "Q6_K"):   # one matrix's price at a width it was never alone at
        for l in (3, 4):
            assert P[f"blk.{l}.ffn_down.weight"][t] == pytest.approx(true_cost(f"blk.{l}.ffn_down.weight", t), rel=0.01)


def test_a_missing_score_stops_it():
    T = model()
    D, S = sweep(T)
    del S["layer|3|ffn|IQ3_XXS"]
    with pytest.raises(SystemExit) as e:
        ps.prices(T, D, S, {}, missing=["mtp.head.weight"])
    assert e.value.code == ps.STOP


def test_the_summed_prices_are_held_against_real_plans():
    T = model()
    D, S = sweep(T)
    P, _ = ps.prices(T, D, S, {}, missing=["mtp.head.weight"])
    named = [n for n in P if ps.LAY.match(n) and n.split(".", 2)[2] in KINDS]
    plans = {"flat": {n: "IQ3_XXS" for n in named}, "low": {n: "IQ2_XXS" for n in named},
             "front": {n: "IQ2_XXS" if int(n.split(".")[1]) < 4 else "IQ4_XS" for n in named},
             "bad": {n: "IQ2_XXS" if n.startswith("blk.4.") else "IQ4_XS" for n in named}}
    pred = {n: ps.foretold(P, L) for n, L in plans.items()}
    real = {n: 0.7 * sum(true_cost(x, t) for x, t in L.items()) for n, L in plans.items()}   # squeezed together they may cost less, all alike
    _, why, f = ps.judge(pred, real, 1.5)
    assert not why and f == pytest.approx(0.7, rel=0.05)
    wrong = {n: {t: v / (30 if n.startswith("blk.4.") else 1) for t, v in o.items()} for n, o in P.items()}   # layer 4 priced like the others
    assert ps.judge({n: ps.foretold(wrong, L) for n, L in plans.items()}, real, 1.5)[1]


def test_a_plan_that_leaves_a_matrix_out_is_stopped(tmp_path, monkeypatch):
    T = model()
    monkeypatch.setattr(ps, "tensors", lambda p: T)
    f = tmp_path / "plan.lines"
    full = [n for n, (w, r, d, t) in T.items() if d >= 2 and n.endswith("weight")]
    a = type("a", (), {"ref": "x", "lines": str(f), "prices": "", "dir": None})
    line = lambda n: "^" + n.replace(".", "\\.") + "$=q4_K\n"
    f.write_text("".join(map(line, full)))
    ps.cmd_cover(a)
    for broken in ([n for n in full if n != "output.weight"], full + ["blk.99.attn_q.weight"]):
        f.write_text("".join(map(line, broken)))
        with pytest.raises(SystemExit) as e:
            ps.cmd_cover(a)
        assert e.value.code == ps.STOP


def test_a_plan_squeezed_harder_than_the_check_went_is_stopped(tmp_path, monkeypatch):
    T = model()
    monkeypatch.setattr(ps, "tensors", lambda p: T)
    full = [n for n, (w, r, d, t) in T.items() if d >= 2 and n.endswith("weight")]
    monkeypatch.setattr(ps, "read_err", lambda ps_: {n: {"IQ2_XXS": 0.1, "IQ4_XS": 0.01} for n in full})
    (tmp_path / "check.json").write_text(ps.json.dumps({"far": 0.01 * len(full)}))
    f = tmp_path / "plan.lines"
    a = type("a", (), {"ref": "x", "lines": str(f), "prices": "p", "dir": str(tmp_path)})
    for t, fine in (("IQ4_XS", True), ("IQ2_XXS", False)):
        f.write_text("".join("^" + n.replace(".", "\\.") + f"$={t}\n" for n in full))
        if fine:
            ps.cmd_cover(a)
        else:
            with pytest.raises(SystemExit) as e:
                ps.cmd_cover(a)
            assert e.value.code == ps.STOP
