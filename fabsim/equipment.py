"""M1 equipment simulator: N tools, each a GEM equipment on its own HSMS passive port.

    python -m fabsim.equipment                       # run all tools + control port 5100
    python -m fabsim.equipment inject --tool ETCH-02 --kind step --channel pressure
    python -m fabsim.equipment clear [--tool ETCH-02]
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import secsgem.common
import secsgem.gem
import secsgem.hsms
import secsgem.secs
from secsgem.secs.variables import F8, I4, U1, U4, String

from .common import DATA_DIR, SEED, get_logger, serve_http
from .events import ALARMS, CE, DV, REPORTS, START_PARAMS, SV, channel_names
from .signals import RECIPES, TOOL_TYPES, TOOLS, Fault, chamber_for, draw_map, wafer_trace

log = get_logger("equipment")
SAMPLE_HZ = float(os.getenv("SAMPLE_HZ", "10"))
WAFER_SECONDS = float(os.getenv("WAFER_SECONDS", "1.0"))
CONTROL_PORT = int(os.getenv("SIM_CONTROL_PORT", "5100"))

HCACK_OK, HCACK_INVALID, HCACK_CANNOT, HCACK_PARAM = 0, 1, 2, 3
DV_TYPES = {"Slot": U4, "Clock": F8, "Seq": U4, "Aborted": U1, "MapIndex": I4, "TraceDt": F8,
            "ch1": F8, "ch2": F8, "ch3": F8, "ch4": F8, "ch5": F8}
CE_ALARM_ON, CE_ALARM_OFF = 3101, 3102


class Tool(secsgem.gem.GemEquipmentHandler):
    def __init__(self, tool_id: str, port: int, pool: dict[str, list[int]], faults: list[Fault]):
        settings = secsgem.hsms.HsmsSettings(
            address="0.0.0.0", port=port, connect_mode=secsgem.hsms.HsmsConnectMode.PASSIVE,
            device_type=secsgem.common.DeviceType.EQUIPMENT)
        super().__init__(settings)
        self._mdln, self._softrev = tool_id, "fabsim-0.1"
        self.tool_id, self.ttype = tool_id, TOOLS[tool_id][0]
        self.pool, self.faults = pool, faults
        self.state, self.lot = "IDLE", ""
        self.seq = 0
        self.emitted: dict[str, int] = {}
        self.lock = threading.Condition()
        self.pause_req = self.abort_req = False
        self.jobs: queue.Queue[dict] = queue.Queue()

        self.status_variables.update({
            SV["ToolState"]: secsgem.gem.StatusVariable(SV["ToolState"], "ToolState", "", String, False),
            SV["CurrentLot"]: secsgem.gem.StatusVariable(SV["CurrentLot"], "CurrentLot", "", String, False),
            SV["Recipe"]: secsgem.gem.StatusVariable(SV["Recipe"], "Recipe", "", String, False),
        })
        for name, dvid in DV.items():
            self.data_values[dvid] = secsgem.gem.DataValue(dvid, name, DV_TYPES.get(name, String), False)
        for name, ceid in CE.items():
            self.collection_events[ceid] = secsgem.gem.CollectionEvent(
                ceid, name, [DV[n] for n in REPORTS[name]])
        self.collection_events[CE_ALARM_ON] = secsgem.gem.CollectionEvent(CE_ALARM_ON, "AlarmOn", [])
        self.collection_events[CE_ALARM_OFF] = secsgem.gem.CollectionEvent(CE_ALARM_OFF, "AlarmOff", [])
        for alid, text in ALARMS.items():
            self.alarms[alid] = secsgem.gem.Alarm(alid, text, text, self.settings.data_items.ALCD.PERSONAL_SAFETY,
                                                  CE_ALARM_ON, CE_ALARM_OFF)
        self._set_svs()

    # ---------- S2F41 remote commands (FR-1.5) ----------
    def _on_s02f41(self, handler, message):
        f = self.settings.streams_functions.decode(message)
        rcmd = f.RCMD.get()
        params = {p["CPNAME"]: p["CPVAL"] for p in f.PARAMS.get()}
        hcack = self.command(rcmd, params)
        log.info("S2F41 %s -> S2F42 HCACK=%s", rcmd, hcack, extra={"tool_id": self.tool_id, "lot_id": self.lot})
        return self.stream_function(2, 42)({"HCACK": hcack, "PARAMS": []})

    def command(self, rcmd: str, params: dict) -> int:
        with self.lock:
            if rcmd == "START":
                if any(p not in params for p in START_PARAMS):
                    return HCACK_PARAM
                if self.state != "IDLE" or self.lot or not self.jobs.empty():
                    return HCACK_CANNOT
                self.lot = params["LOT_ID"]
                self.jobs.put(params)
            elif rcmd == "PAUSE":
                self.pause_req = True
                if self.state == "IDLE" and not self.lot:  # idle tool pauses at once
                    self.state = "PAUSED"
                    self._set_svs()
            elif rcmd == "RESUME":
                if self.state != "PAUSED" and not self.pause_req:
                    return HCACK_CANNOT
                self.pause_req = False
                if not self.lot:
                    self.state = "IDLE"
                    self._set_svs()
            elif rcmd == "ABORT":
                if not self.lot:
                    return HCACK_CANNOT
                self.abort_req = True
            else:
                return HCACK_INVALID
            self.lock.notify_all()
        if rcmd in ("PAUSE", "RESUME") and not self.lot:  # not from the dispatcher thread: S2F42 goes first
            threading.Thread(target=self.emit, args=("StateChange",),
                             kwargs={"ToolStateDV": self.state, "LotID": ""}, daemon=True).start()
        return HCACK_OK

    # ---------- S6F11 emission ----------
    def _set_svs(self) -> None:
        self.status_variables[SV["ToolState"]].value = self.state
        self.status_variables[SV["CurrentLot"]].value = self.lot
        self.status_variables[SV["Recipe"]].value = RECIPES[self.ttype] if self.lot else ""

    def emit(self, name: str, **values) -> None:
        """Send one S6F11 synchronously so events leave in order. Blocks while the host is away
        instead of dropping the event (a real tool would spool it)."""
        ceid = CE[name]
        while True:
            with self.lock:
                self.seq += 1
                values.update(Clock=time.time(), Seq=self.seq)
                for k, v in values.items():
                    self.data_values[DV[k]].value = v
                link = self.registered_collection_events.get(ceid)
                reports = self._build_collection_event(ceid) if link and link.enabled else None
            if reports is not None:
                resp = self.send_and_waitfor_response(
                    self.stream_function(6, 11)({"DATAID": self.seq, "CEID": ceid, "RPT": reports}))
                if resp is not None and resp.header.function == 12:  # S6F12 ack, not S6F0 abort
                    self.emitted[name] = self.emitted.get(name, 0) + 1
                    return
            time.sleep(0.5)

    # ---------- processing ----------
    def run(self) -> None:
        while True:
            job = self.jobs.get()
            try:
                self.process_lot(job["LOT_ID"], job["STEP"], int(job["WAFERS"]))
            except Exception:
                log.exception("lot processing crashed", extra={"tool_id": self.tool_id, "lot_id": job["LOT_ID"]})
            with self.lock:
                self.lot, self.abort_req = "", False
                self.state = "PAUSED" if self.pause_req else "IDLE"
                self._set_svs()
            self.emit("StateChange", ToolStateDV=self.state, LotID="")

    def _set_state(self, state: str) -> None:
        with self.lock:
            self.state = state
            self._set_svs()
        self.emit("StateChange", ToolStateDV=state, LotID=self.lot)

    def process_lot(self, lot: str, step: str, wafers: int) -> None:
        recipe = RECIPES[self.ttype]
        self._set_state("PROCESSING")
        self.emit("LotStart", LotID=lot, Recipe=recipe, Step=step)
        maps, aborted = [], False
        n = max(2, round(SAMPLE_HZ * WAFER_SECONDS))
        for slot in range(1, wafers + 1):
            with self.lock:  # PAUSE takes effect at the wafer boundary
                if self.pause_req and not self.abort_req:
                    self.state = "PAUSED"
                    self._set_svs()
            if self.state == "PAUSED":
                self.emit("StateChange", ToolStateDV="PAUSED", LotID=lot)
                with self.lock:
                    self.lock.wait_for(lambda: not self.pause_req or self.abort_req)
                if not self.abort_req:
                    self._set_state("PROCESSING")
            if self.abort_req:
                aborted = True
                break
            wafer = f"{lot}-{slot:02d}"
            ids = dict(LotID=lot, WaferID=wafer, Slot=slot, Step=step, Chamber=chamber_for(slot), Recipe=recipe)
            self.emit("StepStart", **ids)
            now = time.time()
            active = [f for f in self.faults if f.tool_id == self.tool_id and f.start_ts <= now]
            trace = wafer_trace(self.tool_id, lot, slot, n, SEED, active)
            self._stream_trace(lot, wafer, step, trace, n)
            self._check_alarm(trace)
            self.emit("StepEnd", **ids)
            label = next((f.defect_class for f in active), "none")
            idx = draw_map(self.pool, label, SEED, self.tool_id, lot, slot)
            if idx is not None:
                maps.append(idx)
            for f in active:
                f.wafers += 1
        self.emit("LotEnd", LotID=lot, Step=step, Aborted=int(aborted), MapIndex=maps if not aborted else [])

    def _stream_trace(self, lot: str, wafer: str, step: str, trace: dict, n: int) -> None:
        """TraceData every second of process time (at most SAMPLE_HZ samples per report), paced in real time."""
        names = channel_names(self.tool_id)
        chunk = max(1, int(SAMPLE_HZ))
        dt = 1.0 / SAMPLE_HZ
        for i in range(0, n, chunk):
            k = min(chunk, n - i)
            time.sleep(k * dt)
            vals = {f"ch{j + 1}": [float(x) for x in trace[name][i:i + k]] for j, name in enumerate(names)}
            self.emit("TraceData", LotID=lot, WaferID=wafer, Step=step, TraceDt=dt, **vals)

    def _check_alarm(self, trace: dict) -> None:
        temp = next(c for c in TOOL_TYPES[self.ttype] if c.name == "temperature")
        hot = float(np.max(trace["temperature"])) > temp.nominal + 8 * temp.sd
        if hot != self.alarms[1].set:
            (self.set_alarm if hot else self.clear_alarm)(1)  # S5F1 (FR-1.4)


def load_pool() -> dict[str, list[int]]:
    path = Path(DATA_DIR) / "test_split.npz"
    if not path.exists():
        log.warning("no %s: LotEnd events will carry no wafer maps (run make prepare)", path)
        return {}
    d = np.load(path)
    pool: dict[str, list[int]] = {}
    for label, src in zip(d["label_names"][d["y"]], d["src"], strict=True):
        pool.setdefault(str(label), []).append(int(src))
    return pool


def serve() -> None:
    pool = load_pool()
    faults: list[Fault] = [Fault(**f) for f in json.loads(os.getenv("FAULTS", "[]"))]
    tools = {tid: Tool(tid, port, pool, faults) for tid, (_, port) in TOOLS.items()}
    for t in tools.values():
        t.enable()
        threading.Thread(target=t.run, name=t.tool_id, daemon=True).start()
        log.info("HSMS passive on port %s", t.settings.port, extra={"tool_id": t.tool_id})

    def add_fault(body: dict) -> dict:
        delay = float(body.pop("delay_s", 0))
        f = Fault(**body, start_ts=time.time() + delay)
        faults.append(f)
        log.warning("fault injected: %s", f, extra={"tool_id": f.tool_id})
        return {"ok": True, "fault": f.__dict__}

    def clear(body: dict) -> dict:
        keep = [f for f in faults if body.get("tool_id") not in (None, f.tool_id)]
        faults[:] = keep
        return {"ok": True, "remaining": len(keep)}

    serve_http(CONTROL_PORT, {
        "/health": lambda: {"status": "ok", "tools": {k: t.state for k, t in tools.items()}},
        "/stats": lambda: {k: t.emitted for k, t in tools.items()},
        "/faults": lambda: [f.__dict__ for f in faults],
    }, {"/faults": add_fault, "/faults/clear": clear})
    threading.Event().wait()


def main() -> None:
    import httpx

    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")
    inj = sub.add_parser("inject", help="inject a fault into a running simulator")
    inj.add_argument("--tool", required=True)
    inj.add_argument("--kind", required=True, choices=["step", "drift", "spike", "noise", "defect"])
    inj.add_argument("--channel")
    inj.add_argument("--magnitude", type=float)
    inj.add_argument("--defect-class")
    inj.add_argument("--delay", type=float, default=0.0, help="seconds until the fault starts")
    clr = sub.add_parser("clear")
    clr.add_argument("--tool")
    a = p.parse_args()
    url = os.getenv("SIM_URL", f"http://localhost:{CONTROL_PORT}")
    if a.cmd == "inject":
        body = {"tool_id": a.tool, "kind": a.kind, "channel": a.channel, "magnitude": a.magnitude,
                "defect_class": a.defect_class, "delay_s": a.delay}
        print(httpx.post(f"{url}/faults", json=body).json())
    elif a.cmd == "clear":
        print(httpx.post(f"{url}/faults/clear", json={"tool_id": a.tool}).json())
    else:
        serve()


if __name__ == "__main__":
    main()
