import numpy as np
import pytest

from fabsim.spc import ACTIONS, Chart, Limits, summarize, we_rules, worst_action


def test_summary():
    s = summarize(np.array([1.0, 2.0, 3.0, 4.0]), dt=0.5)
    assert s["mean"] == 2.5 and s["max"] == 4.0
    assert s["slope"] == pytest.approx(2.0)
    assert s["std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))


def test_limits_from_baseline():
    lim = Limits.from_baseline([9, 10, 11])
    assert lim.center == 10 and lim.sigma == 1
    assert (lim.lcl, lim.ucl) == (7, 13)


@pytest.mark.parametrize("z,expected", [
    ([0.1, 3.2], ["WE1"]),
    ([-3.5], ["WE1"]),
    ([2.5, 0.0, 2.1], ["WE2"]),
    ([-2.5, 0.0, 2.1], []),  # 2 of 3 must be on the same side
    ([1.5, 1.2, 0.2, 1.1, 1.3], ["WE3"]),
    ([0.5] * 7 + [0.2], ["WE4"]),
    ([0.5] * 6 + [-0.1, 0.2], []),
    ([0.0, 0.5, -0.5], []),
])
def test_western_electric(z, expected):
    assert we_rules(z) == expected


def test_we_rules_only_fire_on_newest_point():
    assert we_rules([3.5, 0.0]) == []


def test_ewma_catches_small_sustained_shift_that_we1_misses():
    chart = Chart(Limits(0.0, 1.0))
    fired = []
    for _ in range(30):
        fired += chart.add(1.0)  # 1-sigma shift never crosses 3 sigma
    assert "WE1" not in fired
    assert "EWMA" in fired or "WE4" in fired


def test_chart_resets_after_signal():
    chart = Chart(Limits(0.0, 1.0))
    assert chart.add(5.0) == ["WE1", "EWMA"]
    assert chart.n == 0 and chart.ewma is None and not chart.window
    assert chart.add(0.1) == []


def test_in_control_chart_is_quiet():
    rng = np.random.default_rng(1)
    chart = Chart(Limits(0.0, 1.0))
    hits = sum(bool(chart.add(x)) for x in rng.standard_normal(100))
    assert hits <= 3


def test_action_table():
    assert worst_action(["WE4"]) == ACTIONS["WE4"]
    assert worst_action(["WE4", "WE1"]) == "hold_pause"
    assert worst_action([]) == "log"
