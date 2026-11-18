"""Simulator + SPC together, offline: healthy runs stay quiet, injected faults are caught fast."""

import pytest

from fabsim.signals import ROUTE, TOOLS, Fault, draw_map, wafer_trace
from fabsim.spc import BASELINE_WAFERS, Chart, Limits, summarize


def run(seed, lots=10, fault=None, fault_from_lot=99):
    charts, base, viol = {}, {}, []
    for li in range(lots):
        for step in ROUTE:
            tools = [t for t, (ty, _) in TOOLS.items() if ty == step]
            tool = tools[li % len(tools)]
            for slot in range(1, 26):
                active = [fault] if fault and fault.tool_id == tool and li >= fault_from_lot else []
                trace = wafer_trace(tool, f"LOT{li:04d}", slot, 10, seed, active)
                for f in active:
                    f.wafers += 1
                for p, v in trace.items():
                    k, x = (tool, p), summarize(v)["mean"]
                    if k not in charts:
                        base.setdefault(k, []).append(x)
                        if len(base[k]) == BASELINE_WAFERS:
                            charts[k] = Chart(Limits.from_baseline(base[k]))
                        continue
                    for rule in charts[k].add(x):
                        viol.append((tool, p, rule, active[0].wafers if active else 0))
    return viol


def test_trace_is_deterministic():
    a = wafer_trace("ETCH-01", "L1", 3, 10, seed=7)
    b = wafer_trace("ETCH-01", "L1", 3, 10, seed=7)
    assert all((a[k] == b[k]).all() for k in a)


def test_healthy_demo_seed_has_no_false_alarms():
    assert run(seed=7) == []


def test_step_shift_caught_by_we1_on_first_wafer():
    v = [x for x in run(7, 4, Fault("ETCH-02", "step", "pressure"), 2) if x[0] == "ETCH-02" and x[3]]
    assert v[0][2] == "WE1" and v[0][3] == 1


def test_drift_caught_within_10_wafers():
    v = [x for x in run(7, 4, Fault("CVD-01", "drift", "thickness"), 2) if x[0] == "CVD-01" and x[3]]
    assert v[0][2] in ("EWMA", "WE2", "WE3", "WE4") and v[0][3] <= 10


def test_fault_validation_and_defect_mapping():
    assert Fault("ETCH-02", "drift", "pressure").defect_class == "Edge-Ring"
    assert Fault("CMP-01", "defect", defect_class="Donut").defect_class == "Donut"
    with pytest.raises(ValueError):
        Fault("ETCH-02", "step", "thickness")
    with pytest.raises(ValueError):
        Fault("ETCH-02", "melt", "pressure")


def test_draw_map():
    pool = {"none": [1, 2, 3], "Scratch": [9]}
    assert draw_map(pool, "Scratch", 7, "t", "L", 1) == 9
    assert draw_map(pool, "Donut", 7, "t", "L", 1) in (1, 2, 3)
    assert draw_map({}, "none", 7) is None
