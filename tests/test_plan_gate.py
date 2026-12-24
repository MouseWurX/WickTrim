"""The gate, replayed on what Glimmer's runs measured (tests/gate/, numbers from our rented cards, Dec 22 and 23 2026): it must stop
the plan that lost to another maker's file, and pass the one made from corrected prices."""
import glob
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS, D = os.path.join(HERE, "src", "wicktrim", "scripts"), os.path.join(HERE, "tests", "gate")
sys.path.insert(0, SCRIPTS)
import plan_gate as pg  # noqa: E402

TEXTS = ("wiki", "code")
CUTS = (19, 37)   # where the measured groups were cut


@pytest.fixture(scope="module")
def glimmer(tmp_path_factory):
    out = tmp_path_factory.mktemp("prices")
    subprocess.run([sys.executable, os.path.join(SCRIPTS, "plain_correct.py"), "--err", *sorted(glob.glob(os.path.join(HERE, "runs", "prices", "glimmer", "*.tsv"))),
                    "--kld", os.path.join(D, "glimmer-layers.tsv"), "--out", str(out)], check=True, capture_output=True)
    T = pg.read_err(sorted(glob.glob(str(out / "*.tsv"))))
    lines = {n: pg.read_lines(os.path.join(D, f"glimmer-{n}.lines")) for n in ("PLAN-3", "XYLO", "N1")}
    return T, lines, {t: pg.read_kld(os.path.join(D, f"glimmer-{t}.tsv")) for t in TEXTS}


def of(scores, name):
    return {t: scores[t][name] for t in TEXTS}


def test_the_old_plan_is_stopped_and_the_new_one_passes(glimmer):
    _, _, s = glimmer
    good, why = pg.ahead(of(s, "PLAN-3"), of(s, "XYLO"), 0.02)
    assert not good and all("MORE" in w for w in why)
    good, why = pg.ahead(of(s, "N1"), of(s, "XYLO"), 0.02)
    assert good and not any("MORE" in w for w in why)


def test_the_old_prices_are_caught_and_corrected(glimmer):
    T, lines, s = glimmer
    G = pg.Groups(T, CUTS)
    low = {n: "IQ2_XXS" for n in T}
    probes = {t: {g: v for g, v in s[t].items() if g == "XYLO" or G.of(g)} for t in TEXTS}
    rows, f, bad = pg.check_prices(T, lines["XYLO"], low, G, probes, name="XYLO")
    assert len(rows) == 24 and {"front-attn", "mid-ffn"} <= set(bad)
    # with the corrected prices the old plan costs more than the new one, and the planner's own answer is as good as N1
    F = pg.corrected(T, G, f, set(lines["XYLO"].values()))
    budget = sum(pg.size(T[n], t) for n, t in lines["N1"].items())
    new = pg.make_plan(F, budget)
    c = lambda ty: pg.cost(T, G, f, ty)
    assert c(new) <= 1.005 * c(lines["N1"]) < 0.9 * c(lines["PLAN-3"])
    attn = lambda ty: sum(pg.size(T[n], t) for n, t in ty.items() if "attn" in n)
    assert attn(new) < attn(lines["PLAN-3"])   # bytes moved from attention to feed-forward
    # measured against corrected prices, nothing disagrees by depth any more
    rows, _, bad = pg.check_prices({n: {t: (b, d * f[G.cell[n]]) for t, (b, d) in o.items()} for n, o in T.items()}, lines["XYLO"], low, G, probes, name="XYLO")
    assert not bad


def test_the_scale_of_the_tables_does_not_matter(glimmer):
    """tables in units a million times off gave every group a ratio of 1.00: found on a small model, Dec 23 2026"""
    T, lines, s = glimmer
    G, low = pg.Groups(T, CUTS), {n: "IQ2_XXS" for n in T}
    probes = {t: {g: v for g, v in s[t].items() if g == "XYLO" or G.of(g)} for t in TEXTS}
    big = {n: {t: (b, 1e6 * d) for t, (b, d) in o.items()} for n, o in T.items()}
    a, b = (pg.check_prices(x, lines["XYLO"], low, G, probes, name="XYLO") for x in (T, big))
    assert a[2] == b[2] and [r["ratio"] for r in a[0]] == pytest.approx([r["ratio"] for r in b[0]])


def test_the_old_rounding_is_stopped():
    """whole-file scores of that run: a gain on wiki, a loss on code. The few-layer trial itself was never run on that rounding"""
    good, why = pg.ahead({"wiki": (0.068278, 0.0012), "code": (0.056587, 0.0014)}, {"wiki": (0.080175, 0.0012), "code": (0.055580, 0.0013)}, 0.02)
    assert not good and "MORE" in why[1] and "MORE" not in why[0]


def test_a_text_that_was_planned_on_is_refused(tmp_path):
    w = [f"word{i}" for i in range(4000)]
    (tmp_path / "a").write_text(" ".join(w)); (tmp_path / "b").write_text(" ".join(w[1005:3000])); (tmp_path / "c").write_text(" ".join(reversed(w)))
    assert pg.overlap(tmp_path / "b", tmp_path / "a") > 0.9 and pg.overlap(tmp_path / "c", tmp_path / "a") == 0


def require(tmp_path, lines, *more):
    return subprocess.run([sys.executable, os.path.join(SCRIPTS, "plan_gate.py"), "require", "--out", str(tmp_path), "--types", lines, *more], capture_output=True, text=True)


def test_only_the_plan_that_passed_may_go_on(tmp_path):
    new, old = (os.path.join(D, f"glimmer-{n}.lines") for n in ("N1", "PLAN-3"))
    assert require(tmp_path, new).returncode == pg.STOP   # no gate was run
    d = {"judge": {"pass": True}, "trial": {"pass": True}, "plan": {"key": pg.key_of(pg.read_lines(new))}}
    (tmp_path / "gate.json").write_text(json.dumps(d))
    assert require(tmp_path, new).returncode == 0
    assert require(tmp_path, old).returncode == pg.STOP
    assert require(tmp_path, old, "--override", "yes").returncode == pg.STOP
    r = require(tmp_path, old, "--override", "the owner wants this one")
    assert r.returncode == 0 and "OVERRIDDEN" in r.stdout
    assert json.loads((tmp_path / "gate.json").read_text())["override"]["reason"] == "the owner wants this one"


def test_one_step_down():
    o = {"IQ2_XXS": (2062, .9), "IQ3_XXS": (3062, .3), "IQ4_XS": (4250, .1), "Q8_0": (8500, .001)}
    assert [pg.lower(o, t) for t in ("Q8_0", "IQ4_XS", "IQ3_XXS", "IQ2_XXS")] == ["IQ4_XS", "IQ2_XXS", "IQ2_XXS", "IQ2_XXS"]


def test_the_corrected_table_keeps_the_weights_outside_the_layers(tmp_path):
    """a Dory2 run stopped at its last step because the corrected table had lost the word embeddings and the output layer"""
    t = tmp_path / "p.tsv"
    t.write_text("# name\ttype\tbytes\tdrift\nblk.0.attn_q.weight\tQ4_K\t10\t0.1\noutput.weight\tQ4_K\t20\t0.2\ntoken_embd.weight\tQ4_K\t30\t0.3\n")
    assert set(pg.read_err([t])) == {"blk.0.attn_q.weight"}
    assert [l.split("\t")[0] for l in pg.outside([t])] == ["output.weight", "token_embd.weight"]


def test_experts_are_their_own_half():
    n = [f"blk.{i}.{k}.weight" for i in range(6) for k in ("ffn_down_exps", "ffn_up_exps", "attn_q")]
    G = pg.Groups(n)
    assert len(G.of("front-experts")) == 4 and len(G.of("back-attn")) == 2 and pg.trial_layers(dict.fromkeys(n, "IQ2_XXS")) == [1, 3, 5]
    assert pg.trial_layers({x: "Q8_0" if x.startswith("blk.5") else "IQ2_XXS" for x in n}) == [0, 2, 4]   # layer 5 has nothing to round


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
        if args[0] == "types":
            with open(args[2], "w", encoding="utf-8") as f:
                f.write(f"^blk\\.0\\.attn_q\\.weight$={says.get('rival', 'iq3_xxs')}\n")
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
    ask = lambda: g.plan("ref", "im", P("plan.gguf"), P("types.txt"), P("prices.tsv"), P("rival.gguf"), {"plan": {"wiki": P("a")}, "seen": {"read": P("b")}, "judge": {"wiki": P("c")}}, 16, 512)
    return g, ask, ran, says


def test_the_gate_starts_over_for_another_rival(program):
    g, ask, ran, says = program
    says["run"] = {"judge": {"pass": True}}
    assert ask() == says["run"] and "--offload" in ran[-1]
    kept = g.p("kept.txt"); open(kept, "w").close()
    ask()
    assert os.path.exists(kept)          # the same question: what was measured stays
    says["rival"] = "iq2_xxs"; ask()
    assert not os.path.exists(kept) and os.path.exists(g.p("files", "PLAN.gguf"))


def test_a_stop_says_why_and_what_to_do(program):
    from wicktrim import gate
    d = {"stopped": {"check": "plan", "why": ["wiki: 0.2000 against 0.1000, 100.0% MORE drift"]}}
    said = gate.reasons(d, "other.gguf")
    assert "would not beat other.gguf" in said and "100.0% more" in said and "Wikipedia:" in said and "--anyway" in said
    assert all(k in gate.FIX for k in ("plan", "forecast", "text"))


def test_only_the_checked_plan_is_rounded(program):
    from wicktrim import core
    g, _, ran, says = program
    says["exit"] = 3
    with pytest.raises(core.StepFailed, match="not the one that was checked"):
        g.require("types.txt", False)
    says["exit"] = 0; g.require("types.txt", True)
    assert len(ran[-1][-1].split()) >= 3   # plan_gate wants a reason in words


def test_the_scripts_agree_on_what_can_be_rounded():
    from wicktrim import gate
    with open(os.path.join(SCRIPTS, "iq_round.py"), encoding="utf-8") as f:
        said = next(x for x in f if x.startswith("Types: ")).split("Types: ")[1].split(".")[0].split()
    assert set(pg.ROUNDS) == gate.ROUNDS == set(said)


def test_tables_that_claim_far_more_than_the_model_shows_stop_it(glimmer):
    T, lines, s = glimmer
    raw = {t: {"PLAN": s[t]["PLAN-3"], "RIVAL": s[t]["XYLO"]} for t in TEXTS}
    assert not pg.claim(T, lines["PLAN-3"], lines["XYLO"], raw)[2]   # wrong by thirds: check 1 mends that
    assert not pg.jumps(T)
    # Dory2, Dec 24 2026: one stretch of layers priced 100 times too high. The planner starves the rest, and says it wins
    bent = {n: {t: (b, d * (100 if int(pg.NAME.match(n)[1]) < 38 else 1)) for t, (b, d) in o.items()} for n, o in T.items()}
    plan = pg.make_plan(bent, sum(pg.size(T[n], t) for n, t in lines["XYLO"].items()))
    said, real, wrong = pg.claim(bent, plan, lines["XYLO"], {"wiki": {"PLAN": (0.15, 0.001), "RIVAL": (0.10, 0.001)}})
    assert said < 0.6 and wrong
    assert {(a, b) for _, a, b, _ in pg.jumps(bent)} == {(37, 38)}


def test_a_rehearsal_never_opens_the_gate(tmp_path, glimmer):
    _, lines, _ = glimmer
    f = tmp_path / "p.lines"
    pg.write_lines(str(f), lines["N1"])
    g = pg.Gate(str(tmp_path / "g"))
    g.keep(rehearsal=True, judge={"pass": True}, trial={"pass": True}, plan={"key": pg.key_of(lines["N1"])})
    with pytest.raises(SystemExit) as e:
        pg.cmd_require(type("a", (), {"out": str(tmp_path / "g"), "types": str(f), "override": ""}))
    assert e.value.code == pg.STOP
