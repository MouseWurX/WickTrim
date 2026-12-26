"""The owner's rule of 25 December 2026: win clearly overall, and not be worse on any text"""
import math
import random

import pytest

from wicktrim.scripts import keep_rule as k

T = ("wiki", "code", "medicine", "science", "math", "tools", "long")


def go(ratios, noise=0.004, **some):
    r = dict(zip(T, ratios))
    return k.judged({t: (0.1 * x, 0.0) for t, x in r.items()}, {t: (0.1, 0.0) for t in r}, {**dict.fromkeys(r, noise), **some})


@pytest.mark.parametrize("ratios,keep,states", [
    ([.78, .92, .9, .9, .9, .9, .9], True, "ahead"),             # a smaller win on one text is fine
    ([.8, 1.0, 1.005, .9, .9, .9, .9], True, "level"),           # level on some
    ([.5, .5, .5, .5, .5, .5, 1.015], False, "lost"),            # a big win doesn't buy a loss
    ([.99] * 7, False, "ahead"),                                 # sure, but too small
    ([1.0] * 7, False, "level"), ([1.2] * 7, False, "lost")])
def test_the_rule(ratios, keep, states):
    j = go(ratios)
    assert j["keep"] is keep and states in {x["state"] for x in j["texts"].values()}


def test_noise_hides_neither_a_loss_nor_makes_a_win():
    j = go([.8, .8, .8, .8, .8, .8, 1.05], long=0.10)   # 5% behind on little text
    assert not j["keep"] and j["clear"] and j["texts"]["long"]["state"] == "unsure"
    assert not go([.95] * 7, noise=0.10)["keep"]        # 5% ahead, with 3.8% of noise on all seven together


def test_every_text_counts_the_same_and_better_cancels_worse():
    a = k.judged({"wiki": (0.9, 0), "code": (0.0010 / 0.9, 0)}, {"wiki": (1.0, 0), "code": (0.001, 0)})
    assert a["overall"] == pytest.approx(1) and not a["keep"]


def test_a_missing_or_broken_score_is_never_a_win():
    with pytest.raises(ValueError):
        k.judged({"wiki": (0.1, 0)}, {"wiki": (0.2, 0), "code": (0.2, 0)})
    with pytest.raises(ValueError):
        k.judged({}, {})
    for bad in (math.nan, math.inf, -1):
        assert not k.judged({"wiki": (bad, 0), "code": (0.1, 0)}, {"wiki": (0.2, 0), "code": (0.2, 0)})["keep"]
    with pytest.raises(ValueError):
        go([.8] * 7, wiki=math.nan)


def test_noise_from_pieces_is_the_spread_of_the_ratio():
    r = random.Random(1)
    def draw():
        hard = [r.lognormvariate(0, .5) for _ in range(40)]
        return [0.9 * h * r.lognormvariate(0, .1) for h in hard], hard
    L = [draw() for _ in range(400)]
    logs = [math.log(sum(a) / sum(b)) for a, b in L]
    m = sum(logs) / len(logs)
    spread = math.sqrt(sum((x - m) ** 2 for x in logs) / len(logs))
    assert sum(k.paired(a, b) for a, b in L) / len(L) == pytest.approx(spread, rel=0.12)
    assert k.paired([.2, .4], [.1, .2]) == pytest.approx(0) and k.paired([.1, .3], [.2, .2], [1, 3]) > 0
