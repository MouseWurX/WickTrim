"""A whole gate for a tiny made-up model: the sweep's files, the prices, the check and the gate's own folder, written by the real scripts from
made-up scores. The tests then take one thing away and see that nothing goes on."""
import argparse
import json
import os
import sys

import gguf
import numpy as np

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "wicktrim", "scripts")
sys.path.insert(0, SCRIPTS)
import part_sweep as ps  # noqa: E402
import plan_gate as pg  # noqa: E402


def passed(folder, ref, kind, trial=True):
    """folder/gate is a gate that passed for every matrix of `ref` at `kind`"""
    P = lambda *x: os.path.join(str(folder), *x)
    os.makedirs(P("sweep"), exist_ok=True)
    w = gguf.GGUFWriter(P("im.gguf"), "llama")
    names = [n for n, (_, _, d, _) in ps.tensors(ref).items() if d > 1]
    for n in names:
        w.add_tensor(n + ".in_sum2", np.ones(4, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    with open(P("config.json"), "w") as f:
        f.write("{}")
    a = argparse.Namespace(config=P("config.json"), eye=None, eye_imatrix=None, ref=os.path.abspath(ref), imatrix=P("im.gguf"), dir=P("sweep"), also="", squeezed_start=False, texts=[], small=False, prices=P("prices.tsv"), out=P("prices.tsv"), lines=P("plan.lines"), mix=[])
    ps.cmd_arms(a)
    tests = [l.split("\t") for l in open(P("sweep", "arms.tsv")).read().splitlines()]
    v = {(n, t[1:]): 0.01 * 2 ** (8 - ps.bits(t[1:])) for _, n, t in tests}
    with open(P("sweep", "sweep.tsv"), "w") as f:
        f.writelines(f"{k}\t{x}\t{v[n, t[1:]]!r}\t0\n" for k, n, t in tests for x in ps.TEXTS)
    ps.cmd_prices(a)
    kinds = sorted({t for _, t in v}, key=ps.bits)
    with open(P("sweep", "mixes-scores.tsv"), "w") as f:
        for t in kinds[:3]:
            pg.write_lines(P(t + ".lines"), dict.fromkeys(names, t))
            a.mix.append(f"{t}={P(t + '.lines')}")
            f.writelines(f"{t}\t{x}\t{sum(v[n, t] for n in names)!r}\t0\n" for x in ps.TEXTS)
    ps.cmd_check(a)
    g, plan = pg.Gate(P("gate")), dict.fromkeys(names, kind)
    pg.write_lines(g.p("plan.lines"), plan)
    pg.write_lines(a.lines, plan)
    score = lambda x: dict.fromkeys(ps.TEXTS, (x, 0.001))
    g.keep(ref=a.ref, imatrix=a.imatrix, sweep=a.dir, prices=a.prices, plan={"key": pg.key_of(plan)},
           judge={"bytes": 1000, "ours": score(0.08), "rivals": {"other": {"bytes": 1001, "scores": score(0.1)}}})
    if trial:
        g.keep(trial={"rounded": score(0.05), "ordinary": score(0.06)})
    return g, a


def edit(path, fn):
    d = json.load(open(path))
    fn(d)
    json.dump(d, open(path, "w"))
