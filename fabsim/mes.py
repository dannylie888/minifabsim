"""M3 MES-lite: the only code that changes lot state.

Library functions (used by the API) + a service that consumes tool events and dispatches lots.
"""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime

import httpx

from .common import HOST_URL, Health, consume, db_pool, get_logger
from .lot import IllegalTransition, LotState, after_release, after_step_end, check
from .signals import RECIPES, ROUTE

log = get_logger("mes")
INSPECT_GRACE_S = float(os.getenv("INSPECT_GRACE_S", "6"))  # final inspection window before COMPLETE
WAFERS_PER_LOT = int(os.getenv("WAFERS_PER_LOT", "25"))


class NotFound(LookupError):
    pass


def ts(x: float) -> datetime:
    return datetime.fromtimestamp(x, UTC)


async def host_command(tool_id: str, rcmd: str, params: dict | None = None) -> int:
    async with httpx.AsyncClient(timeout=15) as h:
        r = await h.post(f"{HOST_URL}/command", json={"tool_id": tool_id, "rcmd": rcmd, "params": params or {}})
    return r.json()["hcack"] if r.status_code == 200 else -1


# ---------------- lots ----------------
async def create_lots(c, count: int, product: str = "DRAM-A") -> list[str]:
    async with c.transaction():
        await c.execute("LOCK TABLE lots IN EXCLUSIVE MODE")
        n = await c.fetchval("SELECT count(*) FROM lots")
        ids = [f"LOT{n + i + 1:04d}" for i in range(count)]
        for lot in ids:
            await c.execute("INSERT INTO lots (lot_id, product, route) VALUES ($1,$2,$3)", lot, product, ROUTE)
            await c.executemany("INSERT INTO wafers (wafer_id, lot_id, slot) VALUES ($1,$2,$3)",
                                [(f"{lot}-{s:02d}", lot, s) for s in range(1, WAFERS_PER_LOT + 1)])
    log.info("created %d lots", count, extra={"lot_id": ids[0]})
    return ids


async def _set_lot(c, lot: str, **cols) -> None:
    sets = ", ".join(f"{k} = ${i + 2}" for i, k in enumerate(cols))
    await c.execute(f"UPDATE lots SET {sets}, updated_at = now() WHERE lot_id = $1", lot, *cols.values())


# ---------------- holds (FR-3.3 / FR-3.4) ----------------
async def create_hold(c, lot_id: str, source: str, reason_code: str, evidence_ref: str | None = None,
                      tool_id: str | None = None, user: str = "system") -> tuple[int, bool]:
    """Returns (hold_id, created). One open hold per lot and source: repeat detections only add evidence."""
    async with c.transaction():
        lot = await c.fetchrow("SELECT * FROM lots WHERE lot_id = $1 FOR UPDATE", lot_id)
        if lot is None:
            raise NotFound(lot_id)
        dup = await c.fetchval("SELECT hold_id FROM holds WHERE lot_id=$1 AND source=$2 AND state='OPEN'",
                               lot_id, source)
        if dup:
            return dup, False
        if lot["state"] != LotState.ON_HOLD:
            check(lot["state"], LotState.ON_HOLD)
            await _set_lot(c, lot_id, state=LotState.ON_HOLD.value)
        hold_id = await c.fetchval(
            "INSERT INTO holds (lot_id, source, reason_code, evidence_ref, tool_id) VALUES ($1,$2,$3,$4,$5) "
            "RETURNING hold_id", lot_id, source, reason_code, evidence_ref, tool_id)
        await c.execute("INSERT INTO hold_actions (hold_id, action, \"user\", comment) VALUES ($1,'CREATE',$2,$3)",
                        hold_id, user, reason_code)
    log.warning("lot ON_HOLD: %s %s", source, reason_code, extra={"lot_id": lot_id, "tool_id": tool_id})
    return hold_id, True


async def release_hold(c, hold_id: int, disposition: str, user: str, comment: str) -> dict:
    if not comment or not comment.strip():
        raise ValueError("comment is required")
    async with c.transaction():
        hold = await c.fetchrow("SELECT * FROM holds WHERE hold_id = $1 FOR UPDATE", hold_id)
        if hold is None:
            raise NotFound(str(hold_id))
        if hold["state"] != "OPEN":
            raise IllegalTransition(f"hold {hold_id} is already closed")
        lot = await c.fetchrow("SELECT * FROM lots WHERE lot_id = $1 FOR UPDATE", hold["lot_id"])
        closing = [hold_id]
        if disposition == "SCRAP":  # scrapping ends every open hold on the lot
            closing = [r["hold_id"] for r in await c.fetch(
                "SELECT hold_id FROM holds WHERE lot_id = $1 AND state = 'OPEN'", lot["lot_id"])]
        for h in closing:
            await c.execute("UPDATE holds SET state = 'CLOSED' WHERE hold_id = $1", h)
            await c.execute("INSERT INTO hold_actions (hold_id, action, disposition, \"user\", comment) "
                            "VALUES ($1,'CLOSE',$2,$3,$4)", h, disposition, user, comment)
        still_open = await c.fetchval("SELECT count(*) FROM holds WHERE lot_id = $1 AND state = 'OPEN'",
                                      lot["lot_id"])
        out = {"hold_id": hold_id, "lot_id": lot["lot_id"], "lot_state": lot["state"], "tool_command": None,
               "tool_id": lot["tool_id"], "open_holds": still_open}
        if still_open:
            return out
        state, step, cmd = after_release(disposition, lot["current_step"], lot["tool_id"] is not None)
        check(lot["state"], state)
        await _set_lot(c, lot["lot_id"], state=state.value, current_step=step)
        out.update(lot_state=state.value, tool_command=cmd)
    log.info("hold %s released: %s", hold_id, disposition, extra={"lot_id": out["lot_id"], "tool_id": out["tool_id"]})
    return out


# ---------------- tool events -> lot / tool / genealogy ----------------
async def apply_event(c, e: dict) -> None:
    name, tool, lot = e["name"], e["tool_id"], e["lot_id"]
    if name == "StateChange":
        await c.execute("UPDATE tools SET status=$2, updated_at=now() WHERE tool_id=$1", tool, e["payload"]["state"])
    elif name == "ToolOnline":
        await c.execute("UPDATE tools SET status=$2, updated_at=now() WHERE tool_id=$1", tool,
                        e["payload"]["state"] or "IDLE")
    elif name == "ToolOffline":
        await c.execute("UPDATE tools SET status='OFFLINE', updated_at=now() WHERE tool_id=$1", tool)
    elif name == "StepStart":
        p = e["payload"]
        await c.execute(
            "INSERT INTO wafer_steps (wafer_id, step, tool_id, chamber, recipe, start_ts) VALUES ($1,$2,$3,$4,$5,$6) "
            "ON CONFLICT (wafer_id, step, tool_id) DO UPDATE SET start_ts = EXCLUDED.start_ts, end_ts = NULL",
            e["wafer_id"], e["step"], tool, p["Chamber"], p["Recipe"], ts(e["ts"]))
    elif name == "StepEnd":
        await c.execute("UPDATE wafer_steps SET end_ts=$4 WHERE wafer_id=$1 AND step=$2 AND tool_id=$3",
                        e["wafer_id"], e["step"], tool, ts(e["ts"]))
    elif name == "LotEnd":
        async with c.transaction():
            row = await c.fetchrow("SELECT * FROM lots WHERE lot_id=$1 FOR UPDATE", lot)
            if row is None or row["tool_id"] != tool:
                return  # replayed or stale event
            if e["payload"]["aborted"]:
                state = LotState.WAITING if row["state"] == LotState.PROCESSING else LotState(row["state"])
                await _set_lot(c, lot, state=state.value, tool_id=None)
            else:
                state, step = after_step_end(row["state"], row["current_step"])
                await _set_lot(c, lot, state=state.value, current_step=step, tool_id=None)
        log.info("step %s done on %s", e["step"], tool, extra={"lot_id": lot, "tool_id": tool})


# ---------------- dispatcher (FR-3.2) ----------------
async def dispatch_once(pool) -> None:
    async with pool.acquire() as c:
        # final inspection gate: route finished, no open holds, inspection window passed -> COMPLETE
        done = await c.fetch(
            "SELECT lot_id FROM lots WHERE state='WAITING' AND current_step >= array_length(route,1) "
            "AND updated_at < now() - make_interval(secs => $1)", INSPECT_GRACE_S)
        for r in done:
            await _set_lot(c, r["lot_id"], state=LotState.COMPLETE.value)
            log.info("lot COMPLETE", extra={"lot_id": r["lot_id"]})
        waiting = await c.fetch(
            "SELECT lot_id, route[current_step + 1] AS step FROM lots "
            "WHERE state='WAITING' AND current_step < array_length(route,1) ORDER BY created_at, lot_id")
    for lot in waiting:
        async with pool.acquire() as c, c.transaction():
            tool = await c.fetchval(
                "SELECT t.tool_id FROM tools t WHERE t.type=$1 AND t.status='IDLE' "
                "AND NOT EXISTS (SELECT 1 FROM lots l WHERE l.tool_id = t.tool_id) "
                "ORDER BY t.tool_id LIMIT 1 FOR UPDATE SKIP LOCKED", lot["step"])
            if tool is None:
                continue
            row = await c.fetchrow("SELECT state FROM lots WHERE lot_id=$1 FOR UPDATE", lot["lot_id"])
            if row["state"] != LotState.WAITING:  # held meanwhile
                continue
            await _set_lot(c, lot["lot_id"], state=check(row["state"], LotState.PROCESSING).value, tool_id=tool)
            await c.execute("UPDATE tools SET status='PROCESSING' WHERE tool_id=$1", tool)
        params = {"LOT_ID": lot["lot_id"], "STEP": lot["step"], "RECIPE": RECIPES[lot["step"]],
                  "WAFERS": str(WAFERS_PER_LOT)}
        hcack = await host_command(tool, "START", params)
        if hcack != 0:  # tool refused: put the lot back
            async with pool.acquire() as c:
                await c.execute("UPDATE lots SET state='WAITING', tool_id=NULL WHERE lot_id=$1 AND state='PROCESSING'",
                                lot["lot_id"])
            log.warning("START refused HCACK=%s", hcack, extra={"lot_id": lot["lot_id"], "tool_id": tool})
        else:
            log.info("dispatched %s", lot["step"], extra={"lot_id": lot["lot_id"], "tool_id": tool})


async def main() -> None:
    pool = await db_pool()
    health = Health(8202, service="mes")

    async def handle(events: list[dict]) -> None:
        async with pool.acquire() as c:
            for e in events:
                if e["name"] != "TraceData":
                    await apply_event(c, e)

    async def dispatcher() -> None:
        while True:
            try:
                await dispatch_once(pool)
            except Exception:
                log.exception("dispatch failed")
            await asyncio.sleep(1)

    log.info("MES-lite started")
    await asyncio.gather(consume("mes", handle, health, log=log), dispatcher())


if __name__ == "__main__":
    asyncio.run(main())
