"""Real HSMS link on localhost: equipment (passive) <-> host (active). No Redis or DB needed."""

import threading
import time

from fabsim import equipment, host


def test_online_events_and_remote_commands(monkeypatch):
    got = []
    monkeypatch.setattr(host, "publish", got.append)
    monkeypatch.setattr(equipment, "WAFER_SECONDS", 0.2)
    monkeypatch.setattr(host, "EQUIPMENT_HOST", "127.0.0.1")
    tool = equipment.Tool("ETCH-01", 15502, {"none": [1, 2]}, [])
    tool.enable()
    threading.Thread(target=tool.run, daemon=True).start()
    link = host.HostLink("ETCH-01", 15502)
    link.start()
    try:
        deadline = time.time() + 15
        while not link.online and time.time() < deadline:
            time.sleep(0.1)
        assert link.online
        assert link.command("START", {"LOT_ID": "L1", "STEP": "ETCH", "RECIPE": "R", "WAFERS": "2"}) == 0
        assert link.command("START", {"LOT_ID": "L2", "STEP": "ETCH", "RECIPE": "R", "WAFERS": "2"}) == 2
        assert link.command("START", {"LOT_ID": "L2"}) == 3
        deadline = time.time() + 15
        while not any(e["name"] == "LotEnd" for e in got) and time.time() < deadline:
            time.sleep(0.1)
        time.sleep(0.5)
        tool_events = [e for e in got if e["ceid"] != "HOST"]
        names = [e["name"] for e in tool_events]
        assert names[:2] == ["StateChange", "LotStart"]
        assert names.count("StepStart") == names.count("StepEnd") == 2
        assert "TraceData" in names and "LotEnd" in names
        lot_end = next(e for e in got if e["name"] == "LotEnd")
        assert len(lot_end["payload"]["map_index"]) == 2
        assert sum(tool.emitted.values()) == len(tool_events)  # every S6F11 the tool counted reached the host
        assert len({e["event_id"] for e in tool_events}) == len(tool_events)
    finally:
        link.h.disable()
        tool.disable()
