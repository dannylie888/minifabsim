"""Scripted acceptance demo. Runs inside the compose network (make demo).

    python -m fabsim.demo main            # checks 1-6 and 8
    python -m fabsim.demo ingest-start    # check 7, part 1: put lots in flight (then kill ingest)
    python -m fabsim.demo ingest-verify   # check 7, part 2: after restart, rows == emitted events
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import asyncpg
import httpx

from .common import API_URL, DATABASE_URL, MODEL_DIR

SIM_URL = os.getenv("SIM_URL", "http://equipment:5100")
api = httpx.Client(base_url=API_URL, timeout=30)
sim = httpx.Client(base_url=SIM_URL, timeout=10)
results: list[tuple[str, bool, str]] = []


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    say(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return ok


def wait(cond, timeout: float, every: float = 1.0):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(every)
    return None


async def q(sql: str, *args):
    c = await asyncpg.connect(DATABASE_URL)
    try:
        return [dict(r) for r in await c.fetch(sql, *args)]
    finally:
        await c.close()


def sql(s: str, *args) -> list[dict]:
    return asyncio.run(q(s, *args))


def lots_in(ids: list[str]) -> list[dict]:
    return [api.get(f"/lots/{i}").json() for i in ids]


def wait_complete(ids: list[str], timeout: float) -> bool:
    return bool(wait(lambda: all(lot["state"] == "COMPLETE" for lot in lots_in(ids)), timeout, 3))


def open_hold(lot: str, source: str, timeout: float) -> dict | None:
    return wait(lambda: next((h for h in api.get("/holds", params={"lot_id": lot, "state": "OPEN"}).json()
                              if h["source"] == source), None), timeout, 0.5)


def release_all(lot: str, comment: str) -> None:
    for h in api.get("/holds", params={"lot_id": lot, "state": "OPEN"}).json():
        api.post(f"/holds/{h['hold_id']}/release",
                 json={"disposition": "RELEASE", "user": "demo-engineer", "comment": comment})


def scenario_fault(tool: str, kind: str, channel: str | None = None, **kw) -> None:
    sim.post("/faults/clear", json={})
    body = {"tool_id": tool, "kind": kind, "channel": channel, **kw}
    say(f"inject fault {body}")
    sim.post("/faults", json=body).raise_for_status()


def main() -> int:
    t0 = time.time()
    say("1) waiting for 4 tools ONLINE")
    online = wait(lambda: all(t["status"] != "OFFLINE" for t in api.get("/tools").json()), 120)
    check("4 tools ONLINE within 60 s of demo start", bool(online) and time.time() - t0 <= 60,
          f"{time.time() - t0:.1f}s")

    say("2) healthy run: 10 lots, no faults")
    sim.post("/faults/clear", json={})
    healthy = api.post("/lots", json={"count": 10}).json()["lot_ids"]
    done = wait_complete(healthy, 40 * 60)
    holds = [h for lot in healthy for h in api.get("/holds", params={"lot_id": lot}).json()]
    viol = sql("SELECT count(*) AS n FROM violations")[0]["n"]
    check("healthy: 10 lots COMPLETE, 0 holds, 0 SPC violations", done and not holds and viol == 0,
          f"complete={done} holds={len(holds)} violations={viol}")

    say("3) step shift on ETCH-02 pressure")
    scenario_fault("ETCH-02", "step", "pressure")
    lots = api.post("/lots", json={"count": 2}).json()["lot_ids"]
    lot = wait(lambda: next((x["lot_id"] for x in lots_in(lots) if x["tool_id"] == "ETCH-02"), None), 20 * 60)
    hold = open_hold(lot, "SPC", 120) if lot else None
    v = sql("SELECT * FROM violations WHERE lot_id=$1 AND tool_id='ETCH-02' ORDER BY violation_id LIMIT 1", lot)
    lat = None
    if hold and v:
        end = sql("SELECT ts FROM events WHERE name='StepEnd' AND wafer_id=$1 AND tool_id='ETCH-02'", v[0]["wafer_id"])
        lat = (hold["created_at"] - end[0]["ts"]).total_seconds() if end else None
    check("step shift -> WE1 within 1 wafer, lot ON_HOLD < 2 s",
          bool(v) and v[0]["rule"] == "WE1" and v[0]["wafer_id"].endswith("-01") and lat is not None and lat < 2,
          f"lot={lot} first={v[0]['rule'] + ' ' + v[0]['wafer_id'] if v else None} latency={lat and round(lat, 3)}s")
    sim.post("/faults/clear", json={})
    if hold:
        r = api.post(f"/holds/{hold['hold_id']}/release", json={"disposition": "RELEASE", "user": "demo-engineer"})
        r2 = api.post(f"/holds/{hold['hold_id']}/release",
                      json={"disposition": "RELEASE", "user": "demo-engineer", "comment": " "})
        ok_reject = r.status_code == 422 and r2.status_code == 422
        r3 = api.post(f"/holds/{hold['hold_id']}/release", json={
            "disposition": "RELEASE", "user": "demo-engineer", "comment": "pressure controller recalibrated"})
        release_all(lot, "same root cause as first hold")
        resumed = wait(lambda: api.get(f"/lots/{lot}").json()["state"] != "ON_HOLD", 30)
        progressed = wait_complete([lot], 15 * 60)
        check("release without comment rejected; with comment the route resumes",
              ok_reject and r3.status_code == 200 and bool(resumed) and progressed,
              f"no-comment={r.status_code}/{r2.status_code} with-comment={r3.status_code} "
              f"-> {r3.json().get('lot_state')}")
    else:
        check("release without comment rejected; with comment the route resumes", False, "no hold to release")
    wait_complete(lots, 15 * 60)

    say("4) slow drift on CVD-01 thickness")
    scenario_fault("CVD-01", "drift", "thickness")
    lot = api.post("/lots", json={"count": 1}).json()["lot_ids"][0]
    hold = open_hold(lot, "SPC", 10 * 60)
    v = sql("SELECT * FROM violations WHERE lot_id=$1 AND tool_id='CVD-01' ORDER BY violation_id LIMIT 1", lot)
    pause = wait(lambda: sql("SELECT payload FROM events WHERE name='RemoteCommand' AND tool_id='CVD-01' "
                             "AND payload->>'rcmd'='PAUSE'"), 30)
    slot = int(v[0]["wafer_id"][-2:]) if v else None
    hcack = json.loads(pause[-1]["payload"])["hcack"] if pause else None
    check("drift caught by EWMA/WE2-4 within 10 wafers; PAUSE (S2F41) acked by S2F42",
          bool(v) and v[0]["rule"] in ("EWMA", "WE2", "WE3", "WE4") and slot <= 10 and hcack == 0,
          f"first={v[0]['rule'] if v else None} at wafer {slot}, S2F42 HCACK={hcack}")
    sim.post("/faults/clear", json={})
    release_all(lot, "CVD-01 chamber cleaned, drift removed")
    wait_complete([lot], 15 * 60)

    if not (Path(MODEL_DIR) / "wafermap_cnn.pt").exists():
        say("SKIP  checks 5 and 8: no trained wafer-map model (make train)")
        return summary()

    say("5) injected wafer-map defect (Edge-Ring) on CMP-01")
    scenario_fault("CMP-01", "defect", defect_class="Edge-Ring")
    lot = api.post("/lots", json={"count": 1}).json()["lot_ids"][0]
    hold = open_hold(lot, "WAFERMAP", 15 * 60)
    preds = api.get("/predictions", params={"lot_id": lot}).json()
    cmp_preds = [p for p in preds if p["tool_id"] == "CMP-01"]
    edge = sum(p["label"] == "Edge-Ring" for p in cmp_preds)
    img = api.get(hold["evidence_ref"]) if hold else None
    check("injected defect predicted correctly, lot held, map linked as evidence",
          bool(hold) and edge > len(cmp_preds) / 2 and img is not None and img.status_code == 200
          and img.headers["content-type"] == "image/png",
          f"reason={hold and hold['reason_code']} Edge-Ring {edge}/{len(cmp_preds)} "
          f"evidence={hold and hold['evidence_ref']}")
    sim.post("/faults/clear", json={})
    release_all(lot, "CMP-01 pad replaced")

    say("8) classifier test-split metrics")
    mpath = Path(MODEL_DIR) / "metrics.json"
    m = json.loads(mpath.read_text()) if mpath.exists() else {}
    f1 = m.get("macro_f1_defects", 0)
    check("classifier macro-F1 >= 0.80 on WM-811K held-out test split", f1 >= 0.80, f"macro-F1={f1:.4f}")
    return summary()


def summary() -> int:
    print("\n==== acceptance summary ====")
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")
    return 0 if all(ok for _, ok, _ in results) else 1


def emitted() -> int:
    return sum(n for tool in sim.get("/stats").json().values() for n in tool.values())


def stored() -> int:
    return sql("SELECT count(*) AS n FROM events WHERE ceid NOT IN ('HOST', 'S5F1')")[0]["n"]


def ingest_start() -> int:
    lots = api.post("/lots", json={"count": 2}).json()["lot_ids"]
    wait(lambda: any(x["state"] == "PROCESSING" for x in lots_in(lots)), 600)
    Path("/tmp/ingest_lots").write_text(json.dumps(lots))
    say(f"lots {lots} in flight; stored={stored()} emitted={emitted()}")
    return 0


def ingest_verify() -> int:
    lots = api.get("/lots", params={"state": "PROCESSING"}).json()
    say(f"after restart: waiting for in-flight lots {[x['lot_id'] for x in lots]} and the backlog to drain")
    wait(lambda: not api.get("/lots", params={"state": "PROCESSING"}).json(), 20 * 60, 3)
    same = wait(lambda: stored() == emitted(), 120, 2)
    check("killing ingest mid-run loses no events (rows == emitted)", bool(same),
          f"stored={stored()} emitted={emitted()}")
    return summary()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    sys.exit({"main": main, "ingest-start": ingest_start, "ingest-verify": ingest_verify}[cmd]())
