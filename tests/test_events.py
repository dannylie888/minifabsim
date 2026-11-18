import pytest

from fabsim.events import CE, REPORTS, as_list, event_id, normalize_s5f1, normalize_s6f11


def values(name, **kv):
    return [kv[k] for k in REPORTS[name]]


def test_event_id_is_deterministic():
    a = event_id("ETCH-01", 3003, 1700000000.123456, 42)
    assert a == event_id("ETCH-01", 3003, 1700000000.123456, 42)
    assert a != event_id("ETCH-01", 3003, 1700000000.123456, 43)
    assert a != event_id("ETCH-02", 3003, 1700000000.123456, 42)


def test_step_end():
    e = normalize_s6f11("ETCH-02", CE["StepEnd"], values(
        "StepEnd", LotID="LOT0001", WaferID="LOT0001-03", Slot=3, Step="ETCH", Chamber="A",
        Recipe="ETCH_POLY_A", Clock=1700000000.5, Seq=9))
    assert e["name"] == "StepEnd" and e["ceid"] == "3003"
    assert (e["tool_id"], e["lot_id"], e["wafer_id"], e["step"]) == ("ETCH-02", "LOT0001", "LOT0001-03", "ETCH")
    assert e["ts"] == 1700000000.5
    assert e["payload"] == {"Slot": 3, "Chamber": "A", "Recipe": "ETCH_POLY_A"}
    assert e["event_id"] == event_id("ETCH-02", 3003, 1700000000.5, 9)


def test_trace_maps_channels_and_scalars():
    e = normalize_s6f11("CVD-01", CE["TraceData"], values(
        "TraceData", LotID="L", WaferID="L-01", Step="CVD", TraceDt=0.1,
        ch1=[1.0, 2.0], ch2=400.0, ch3=[], ch4=[3.0], ch5=[5.0, 6.0], Clock=1.0, Seq=1))
    ch = e["payload"]["channels"]
    assert list(ch) == ["pressure", "temperature", "gas_flow", "rf_power", "thickness"]
    assert ch["pressure"] == [1.0, 2.0] and ch["temperature"] == [400.0] and ch["gas_flow"] == []
    assert e["payload"]["dt"] == 0.1


def test_lot_end_and_state_change():
    e = normalize_s6f11("CMP-01", CE["LotEnd"], values(
        "LotEnd", LotID="L", Step="CMP", Aborted=0, MapIndex=17, Clock=2.0, Seq=5))
    assert e["payload"] == {"aborted": False, "map_index": [17]}
    s = normalize_s6f11("CMP-01", CE["StateChange"], values(
        "StateChange", ToolStateDV="PAUSED", LotID="", Clock=3.0, Seq=6))
    assert s["payload"] == {"state": "PAUSED"} and s["lot_id"] is None


def test_wrong_value_count_rejected():
    with pytest.raises(ValueError):
        normalize_s6f11("CMP-01", CE["LotEnd"], [1, 2])


def test_alarm():
    on = normalize_s5f1("ETCH-01", 1, 0x80 | 1, "OverTemperature", 5.0)
    off = normalize_s5f1("ETCH-01", 1, 1, "OverTemperature", 6.0)
    assert on["name"] == "AlarmSet" and off["name"] == "AlarmClear" and on["ceid"] == "S5F1"


def test_as_list():
    assert as_list(None) == [] and as_list(3) == [3] and as_list([1, 2]) == [1, 2]
