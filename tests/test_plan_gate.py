"""The gate: nothing is rounded before every part was tested and the plan beat the rivals' real files. Glimmer's scores are from our rented cards
(tests/gate/, Dec 22 and 23 2026)."""
import json
import os
import subprocess
import sys

import gguf
import numpy as np
import pytest

from gatekit import SCRIPTS, edit, passed, pg, ps

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate")
TEXTS = ("wiki", "code")


def of(name):
    return {t: pg.read_kld(os.path.join(D, f"glimmer-{t}.tsv"))[name] for t in TEXTS}


def test_the_old_plan_is_stopped_and_the_new_one_passes():
    good, why = pg.beats(of("PLAN-3"), of("XYLO"))
    assert not good and all("MORE" in w for w in why)
    good, why = pg.beats(of("N1"), of("XYLO"))
    assert good and not any("MORE" in w for w in why)


def test_the_old_rounding_is_stopped():
    """whole-file scores of that run: a gain on wiki, a loss on code"""
    good, why = pg.ahead({"wiki": (0.068278, 0.0012), "code": (0.056587, 0.0014)}, {"wiki": (0.080175, 0.0012), "code": (0.055580, 0.0013)}, pg.GAIN)
    assert not good and "MORE" in why[1] and "MORE" not in why[0]


def test_a_text_that_was_planned_on_is_refused(tmp_path):
    w = [f"word{i}" for i in range(4000)]
    (tmp_path / "a").write_text(" ".join(w)); (tmp_path / "b").write_text(" ".join(w[1005:3000])); (tmp_path / "c").write_text(" ".join(reversed(w)))
    assert pg.overlap(tmp_path / "b", tmp_path / "a") > 0.9 and pg.overlap(tmp_path / "c", tmp_path / "a") == 0


@pytest.fixture
def model(tmp_path):
    ref = str(tmp_path / "ref.gguf")
    w = gguf.GGUFWriter(ref, "llama")
    for i in range(6):
        w.add_tensor(f"blk.{i}.ffn_up.weight", np.ones((4, 64), np.float32))
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(64, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return tmp_path, ref


def require(g, a, env=None, *more):
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "plan_gate.py"), "require", "--out", g.dir, "--ref", a.ref, "--types", a.lines, *more], capture_output=True, text=True, env={**os.environ, **(env or {})})
    return r.returncode, r.stdout + r.stderr


def test_only_the_plan_that_passed_may_go_on(model):
    d, ref = model
    g, a = passed(d, ref, "Q5_0")
    rc, said = require(g, a)
    assert rc == 0 and "every part was tested alone at every size" in said
    pg.write_lines(a.lines, dict.fromkeys(pg.read_lines(a.lines), "Q4_0"))
    assert require(g, a)[0] == pg.STOP


@pytest.mark.parametrize("what", ["a missing test", "no gate", "no rival", "not beaten", "beaten on wiki only", "another size", "no code", "no medicine", "a trial without math", "no trial", "a bad trial", "written in by hand", "another table", "no check"])
def test_what_is_missing_stops_it(model, what):
    d, ref = model
    g, a = passed(d, ref, "Q5_0")
    if what == "a missing test":
        p = os.path.join(a.dir, "sweep.tsv")
        L = open(p).read().splitlines(True)
        open(p, "w").writelines(L[1:])
    elif what == "no gate":
        os.remove(g.path)
    elif what == "another table":
        open(a.prices, "a").write("\n")
    elif what == "no check":
        os.remove(os.path.join(a.dir, "check.json"))
    else:
        edit(g.path, {"no rival": lambda x: x["judge"].update(rivals={}), "not beaten": lambda x: x["judge"]["rivals"]["other"].update(scores=dict.fromkeys(pg.part_sweep.TEXTS, [0.08, 0])),
                      "beaten on wiki only": lambda x: x["judge"]["rivals"]["other"]["scores"].update(code=[0.07, 0]), "another size": lambda x: x["judge"]["rivals"]["other"].update(bytes=900),
                      "no code": lambda x: (x["judge"]["ours"].pop("code"), x["judge"]["rivals"]["other"]["scores"].pop("code")), "no medicine": lambda x: (x["judge"]["ours"].pop("medicine"), x["judge"]["rivals"]["other"]["scores"].pop("medicine")),
                      "no trial": lambda x: x.pop("trial"), "a trial without math": lambda x: (x["trial"]["rounded"].pop("math"), x["trial"]["ordinary"].pop("math")),
                      "a bad trial": lambda x: x["trial"]["rounded"].update(code=[0.07, 0]),
                      "written in by hand": lambda x: x.update(judge={"pass": True}, trial={"pass": True}, override={"reason": "the owner wants this one"})}[what])
    rc, said = require(g, a, {"GATE_OVERRIDE": "the owner wants this one", "GO_ON": "1", "KC_SMALL": "1"})
    assert rc == pg.STOP and "STOP" in said, said


def test_a_smaller_file_may_be_judged_but_still_has_to_win(model):
    d, ref = model
    g, a = passed(d, ref, "Q5_0")
    edit(g.path, lambda x: x["judge"]["rivals"]["other"].update(bytes=round(x["judge"]["bytes"] * 1.03)))
    assert require(g, a)[0] == 0
    edit(g.path, lambda x: x["judge"]["rivals"]["other"].update(scores=dict.fromkeys(pg.part_sweep.TEXTS, [0.08, 0])))
    assert require(g, a)[0] == pg.STOP


def test_there_is_no_way_past_it(model):
    d, ref = model
    g, a = passed(d, ref, "Q5_0", trial=False)
    for more in (("--override", "the owner wants this one"), ("--anyway",), ("--rehearse",)):
        assert require(g, a, None, *more)[0] == 2
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "plan_gate.py"), "run", "--help"], capture_output=True, text=True).stdout
    assert not any(x in r for x in ("--lead", "--off ", "--far", "--rehearse", "--rival ")) and "--rival-file" in r


def test_before_the_trial_only_its_own_layers_may_be_rounded(model):
    d, ref = model
    g, a = passed(d, ref, "Q5_0", trial=False)
    types = pg.read_lines(a.lines)
    pg.allow(g.dir, ref, types, {1, 3, 5})
    for layers in ({0}, {1, 2}, None):
        with pytest.raises(SystemExit) as e:
            pg.allow(g.dir, ref, types, layers)
        assert e.value.code == pg.STOP


def test_two_rivals_of_one_name_are_not_read_as_one():
    assert list(pg.by_name(["a/x.gguf", "a/y.gguf", "a/x.gguf"])) == ["x", "y"]
    with pytest.raises(SystemExit):
        pg.by_name(["a/x.gguf", "b/x.gguf"])


def test_the_layers_of_the_trial():
    n = [f"blk.{i}.{k}.weight" for i in range(6) for k in ("ffn_down_exps", "ffn_up_exps", "attn_q")]
    assert pg.trial_layers(dict.fromkeys(n, "IQ2_XXS")) == [1, 3, 5]
    assert pg.trial_layers({x: "Q8_0" if x.startswith("blk.5") else "IQ2_XXS" for x in n}) == [0, 2, 4]   # layer 5 has nothing to round


def test_the_scripts_agree_on_what_can_be_rounded():
    from wicktrim import gate
    with open(os.path.join(SCRIPTS, "iq_round.py"), encoding="utf-8") as f:
        said = next(x for x in f if x.startswith("Types: ")).split("Types: ")[1].split(".")[0].split()
    assert set(pg.ROUNDS) == gate.ROUNDS == set(said)


# --- the program around it ------------------------------------------------------------------------------------------------

class FakeLlama:
    def __getitem__(self, tool): return os.path.join("llama", "bin", tool)
    def env(self, tool=""): return {}


@pytest.fixture
def program(tmp_path, monkeypatch):
    """wicktrim's side of the gate, with the script's work replaced by the answers in `says`"""
    from wicktrim import core, gate
    ran, says = [], {}

    def python(name, args, log, env=None, ok=(0,)):
        ran.append(args)
        if args[0] == "run":
            with open(os.path.join(args[2], "gate.json"), "w", encoding="utf-8") as f:
                json.dump(says["run"], f)
        return says.get("exit", 0)
    monkeypatch.setattr(core, "python", python)
    for n in ("plan.gguf", "types.txt", "prices.tsv", "a", "b", "c", "rival.gguf"):
        (tmp_path / n).write_text(n)
    (tmp_path / "logs").mkdir()
    P = lambda n: str(tmp_path / n)
    g = gate.Gate(P("gate"), P("logs"), FakeLlama())
    ask = lambda: g.plan("ref", "im", P("plan.gguf"), P("types.txt"), "sweep", P("prices.tsv"), [P("rival.gguf")], {"seen": {"read": P("b")}, "judge": {"wiki": P("c"), "code": P("a")}, "words": {}}, "reader")
    return g, ask, ran, says, P


def test_the_gate_starts_over_for_another_rival(program):
    g, ask, ran, says, P = program
    says["run"] = {"judge": {}}
    assert ask() == says["run"] and "--offload" in ran[-1] and "--sweep" in ran[-1] and "--rival-file" in ran[-1]
    kept = g.p("kept.txt"); open(kept, "w").close()
    ask()
    assert os.path.exists(kept)          # the same question: what was measured stays
    open(P("rival.gguf"), "w").write("another file"); ask()
    assert not os.path.exists(kept) and os.path.exists(g.p("files", "PLAN.gguf"))


def test_the_gate_starts_over_after_an_upgrade(program, monkeypatch):
    from wicktrim import core
    g, ask, ran, says, P = program
    says["run"] = {"judge": {}}
    ask(); kept = g.p("kept.txt"); open(kept, "w").close()
    monkeypatch.setattr(core, "script", lambda n: P("a"))   # a newer plan_gate.py refuses an older one's folder
    ask()
    assert not os.path.exists(kept)


def test_a_stop_says_why_and_what_to_do():
    from wicktrim import gate
    said = gate.reasons({"stopped": {"check": "plan", "why": ["wiki: 0.2000 against 0.1000, 100.0% MORE drift"]}}, "other.gguf")
    assert "would not beat other.gguf" in said and "100.0% more" in said and "Wikipedia:" in said and "anyway" not in said
    assert all(k in gate.FIX for k in ("parts", "size", "plan", "rounding", "text"))
