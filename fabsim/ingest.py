"""M2 ingestion writer: Redis Stream -> TimescaleDB in batches, idempotent on event_id (FR-2.3)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

from .common import Health, consume, db_pool, get_logger

log = get_logger("ingest")


def ts(x: float) -> datetime:
    return datetime.fromtimestamp(x, UTC)


def trace_rows(e: dict) -> list[tuple]:
    p = e["payload"]
    return [(ts(e["ts"] - (len(vals) - 1 - i) * p["dt"]), e["tool_id"], e["wafer_id"], e["step"], param, v)
            for param, vals in p["channels"].items() for i, v in enumerate(vals)]


async def main() -> None:
    pool = await db_pool()
    health = Health(8201, service="ingest")

    async def handle(events: list[dict]) -> None:
        rows = [(e["event_id"], e["tool_id"], e["lot_id"], e["wafer_id"], e["ceid"], e["name"], ts(e["ts"]),
                 json.dumps(e["payload"])) for e in events]
        traces = [r for e in events if e["name"] == "TraceData" for r in trace_rows(e)]
        async with pool.acquire() as c, c.transaction():
            await c.executemany(
                "INSERT INTO events (event_id, tool_id, lot_id, wafer_id, ceid, name, ts, payload) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT (event_id) DO NOTHING", rows)
            if traces:
                await c.executemany(
                    "INSERT INTO trace (ts, tool_id, wafer_id, step, param, value) VALUES ($1,$2,$3,$4,$5,$6) "
                    "ON CONFLICT DO NOTHING", traces)
        health.tick(last_batch=len(rows))

    log.info("ingest consumer started")
    await consume("ingest", handle, health, log=log)


if __name__ == "__main__":
    asyncio.run(main())
