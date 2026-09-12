"""GEM variable/event catalogue shared by equipment and host, plus event normalization (FR-2.2)."""

from __future__ import annotations

import hashlib
from typing import Any

from .signals import TOOL_TYPES, TOOLS

SV = {"ToolState": 1101, "CurrentLot": 1102, "Recipe": 1103}  # 1001+ are secsgem built-ins
DV = {
    "LotID": 2001, "WaferID": 2002, "Slot": 2003, "Step": 2004, "Recipe": 2005, "Chamber": 2006,
    "Clock": 2007, "Seq": 2008, "Aborted": 2009, "MapIndex": 2010, "TraceDt": 2011, "ToolStateDV": 2012,
    "ch1": 2101, "ch2": 2102, "ch3": 2103, "ch4": 2104, "ch5": 2105,
}
CE = {"LotStart": 3001, "StepStart": 3002, "StepEnd": 3003, "LotEnd": 3004, "TraceData": 3005, "StateChange": 3006}
CE_NAMES = {v: k for k, v in CE.items()}
_WAFER = ["LotID", "WaferID", "Slot", "Step", "Chamber", "Recipe"]
REPORTS: dict[str, list[str]] = {
    "LotStart": ["LotID", "Recipe", "Step", "Clock", "Seq"],
    "StepStart": [*_WAFER, "Clock", "Seq"],
    "StepEnd": [*_WAFER, "Clock", "Seq"],
    "LotEnd": ["LotID", "Step", "Aborted", "MapIndex", "Clock", "Seq"],
    "TraceData": ["LotID", "WaferID", "Step", "TraceDt", "ch1", "ch2", "ch3", "ch4", "ch5", "Clock", "Seq"],
    "StateChange": ["ToolStateDV", "LotID", "Clock", "Seq"],
}
ALARMS = {1: "OverTemperature"}
COMMANDS = ("START", "PAUSE", "RESUME", "ABORT")
START_PARAMS = ["LOT_ID", "STEP", "RECIPE", "WAFERS"]


def event_id(tool_id: str, ceid: int | str, ts: float, data_id: int | str) -> str:
    """Deterministic id: replays of the same report never create a second row."""
    return hashlib.sha1(f"{tool_id}|{ceid}|{ts:.6f}|{data_id}".encode()).hexdigest()[:20]


def as_list(v: Any) -> list:
    """secsgem returns a scalar for 1-element numeric items and [] for empty ones."""
    if v is None:
        return []
    return list(v) if isinstance(v, list | tuple) else [v]


def channel_names(tool_id: str) -> list[str]:
    return [c.name for c in TOOL_TYPES[TOOLS[tool_id][0]]]


def make_event(tool_id: str, ceid: int | str, name: str, ts: float, data_id: int | str,
               payload: dict[str, Any], lot_id: str | None = None, wafer_id: str | None = None,
               step: str | None = None) -> dict[str, Any]:
    return {"event_id": event_id(tool_id, ceid, ts, data_id), "tool_id": tool_id, "ceid": str(ceid),
            "name": name, "lot_id": lot_id or None, "wafer_id": wafer_id or None, "step": step or None,
            "ts": ts, "payload": payload}


def normalize_s6f11(tool_id: str, ceid: int, values: list[Any]) -> dict[str, Any]:
    """S6F11 report values (in REPORTS order) -> normalized JSON event."""
    name = CE_NAMES[int(ceid)]
    d = dict(zip(REPORTS[name], values, strict=True))
    ts, seq = float(d.pop("Clock")), d.pop("Seq")
    lot, wafer, step = d.pop("LotID", None), d.pop("WaferID", None), d.pop("Step", None)
    if name == "TraceData":
        d = {"dt": float(d.pop("TraceDt")),
             "channels": {ch: [float(x) for x in as_list(d[f"ch{i + 1}"])]
                          for i, ch in enumerate(channel_names(tool_id))}}
    elif name == "LotEnd":
        d = {"aborted": bool(d["Aborted"]), "map_index": [int(x) for x in as_list(d["MapIndex"])]}
    elif name == "StateChange":
        d = {"state": d["ToolStateDV"]}
    return make_event(tool_id, ceid, name, ts, seq, d, lot, wafer, step)


def normalize_s5f1(tool_id: str, alid: int, alcd: int, altx: str, ts: float) -> dict[str, Any]:
    alarm_set = bool(alcd & 0x80)
    return make_event(tool_id, "S5F1", "AlarmSet" if alarm_set else "AlarmClear", ts, alid,
                      {"alid": alid, "alcd": alcd, "text": altx})
