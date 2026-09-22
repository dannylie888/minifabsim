"""M2 host / EAP: one HSMS-active GEM host link per tool, event normalization, internal command API.

secsgem runs its own threads. Each S6F11 / S5F1 callback writes the normalized event to Redis
*before* returning, so the S6F12/S5F2 ack means "durably queued"; the tool blocks (backpressure)
if Redis is away. Commands go the other way: FastAPI (asyncio) -> asyncio.to_thread -> S2F41.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time

import redis
import secsgem.common
import secsgem.gem
import secsgem.hsms
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .common import EQUIPMENT_HOST, REDIS_URL, STREAM, get_logger
from .events import ALARMS, CE, COMMANDS, DV, REPORTS, SV, make_event, normalize_s5f1, normalize_s6f11
from .signals import TOOLS

log = get_logger("host")
rds = redis.Redis.from_url(REDIS_URL, decode_responses=True)


def publish(event: dict) -> None:
    """Blocking XADD with retry: called from secsgem threads before the message is acked."""
    while True:
        try:
            rds.xadd(STREAM, {"e": json.dumps(event)}, maxlen=2_000_000, approximate=True)
            return
        except redis.RedisError:
            log.warning("redis unavailable, retrying", extra={"tool_id": event["tool_id"]})
            time.sleep(1)


class HostLink:
    def __init__(self, tool_id: str, port: int):
        self.tool_id = tool_id
        self.online = False
        settings = secsgem.hsms.HsmsSettings(
            address=EQUIPMENT_HOST, port=port, connect_mode=secsgem.hsms.HsmsConnectMode.ACTIVE,
            device_type=secsgem.common.DeviceType.HOST)
        self.h = secsgem.gem.GemHostHandler(settings)
        self.h.events.handler_communicating += self._on_communicating
        self.h.events.disconnected += self._on_disconnected
        self.h.events.collection_event_received += self._on_ce
        self.h.events.alarm_received += self._on_alarm
        self.cmd_lock = threading.Lock()

    def start(self) -> None:
        self.h.enable()

    def _on_communicating(self, _data: dict) -> None:
        # S1F13/14 done. Setup needs request/response, so not on the dispatcher thread.
        threading.Thread(target=self._setup, daemon=True).start()

    def _setup(self) -> None:
        try:
            self.h.go_online()  # S1F17
            self.h.clear_collection_events()  # S2F33/S2F37 with empty lists
            for name, ceid in CE.items():  # S2F33 define, S2F35 link, S2F37 enable
                self.h.subscribe_collection_event(ceid, [DV[n] for n in REPORTS[name]], report_id=ceid)
            for alid in ALARMS:
                self.h.enable_alarm(alid)  # S5F3
            sv = self.h.request_svs([SV["ToolState"], SV["CurrentLot"]])  # S1F3
            state, lot = (sv.get() if hasattr(sv, "get") else sv) or ["IDLE", ""]
            self.online = True
            log.info("tool ONLINE, reports linked", extra={"tool_id": self.tool_id})
            publish(make_event(self.tool_id, "HOST", "ToolOnline", time.time(), "online",
                               {"state": state, "lot": lot}))
        except Exception:
            log.exception("online setup failed", extra={"tool_id": self.tool_id})

    def _on_disconnected(self, _data: dict) -> None:
        if self.online:
            self.online = False
            log.warning("tool OFFLINE, reconnecting", extra={"tool_id": self.tool_id})
            publish(make_event(self.tool_id, "HOST", "ToolOffline", time.time(), "offline", {}))

    def _on_ce(self, data: dict) -> None:
        ceid = data["ceid"].get()
        if ceid not in CE.values():
            return
        try:
            ev = normalize_s6f11(self.tool_id, ceid, [v["value"] for v in data["values"]])
        except Exception:
            log.exception("bad S6F11 report", extra={"tool_id": self.tool_id})
            raise  # secsgem answers S6F0, so the tool resends
        publish(ev)
        if ev["name"] != "TraceData":
            log.debug("%s", ev["name"], extra={"tool_id": self.tool_id, "lot_id": ev["lot_id"]})

    def _on_alarm(self, data: dict) -> None:
        ev = normalize_s5f1(self.tool_id, data["alid"].get(), data["code"].get(), data["text"].get(), time.time())
        log.warning("alarm %s", ev["name"], extra={"tool_id": self.tool_id})
        publish(ev)

    def command(self, rcmd: str, params: dict[str, str]) -> int:
        with self.cmd_lock:
            resp = self.h.send_remote_command(rcmd, [[k, str(v)] for k, v in params.items()])  # S2F41
        hcack = int(resp.HCACK.get()) if resp is not None else -1  # S2F42
        publish(make_event(self.tool_id, "HOST", "RemoteCommand", time.time(), f"{rcmd}-{time.time_ns()}",
                           {"rcmd": rcmd, "params": params, "hcack": hcack}, lot_id=params.get("LOT_ID")))
        log.info("S2F41 %s -> HCACK %s", rcmd, hcack, extra={"tool_id": self.tool_id,
                                                              "lot_id": params.get("LOT_ID")})
        return hcack


links = {tid: HostLink(tid, port) for tid, (_, port) in TOOLS.items()}
app = FastAPI(title="FabSim host/EAP command API")


class Command(BaseModel):
    tool_id: str
    rcmd: str
    params: dict[str, str] = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "online": {t: link.online for t, link in links.items()}}


@app.post("/command")
async def command(c: Command) -> dict:
    """FR-2.5: other services send S2F41 through here."""
    link = links.get(c.tool_id)
    if link is None or c.rcmd not in COMMANDS:
        raise HTTPException(404, "unknown tool or command")
    if not link.online:
        raise HTTPException(503, f"{c.tool_id} is OFFLINE")
    hcack = await asyncio.to_thread(link.command, c.rcmd, c.params)
    return {"tool_id": c.tool_id, "rcmd": c.rcmd, "hcack": hcack, "accepted": hcack == 0}


def main() -> None:
    for link in links.values():
        link.start()
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("HOST_PORT", "8100")), log_level="warning")


if __name__ == "__main__":
    main()
