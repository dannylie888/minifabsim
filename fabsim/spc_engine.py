"""M4 SPC engine: trace -> wafer summaries at StepEnd -> X-bar/WE + EWMA -> violation -> hold (+ PAUSE).

Charts are per tool x step x parameter on the wafer mean. Limits come from the first BASELINE_WAFERS
healthy wafers of each chart, stored in control_limits (versioned).
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from datetime import UTC, datetime

import httpx
import numpy as np

from .common import API_URL, Health, consume, db_pool, get_logger
from .mes import host_command
from .spc import BASELINE_WAFERS, SEVERITY, Chart, Limits, summarize, worst_action

log = get_logger("spc")


class Engine:
    def __init__(self, pool) -> None:
        self.pool = pool
        self.buf: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self.dt: dict[tuple, float] = {}
        self.charts: dict[str, Chart] = {}
        self.paused: set[tuple[str, str]] = set()
        self.http = httpx.AsyncClient(timeout=10)

    async def load(self) -> None:
        async with self.pool.acquire() as c:
            rows = await c.fetch("SELECT DISTINCT ON (chart_id) chart_id, center, sigma FROM control_limits "
                                 "ORDER BY chart_id, version DESC")
        self.charts = {r["chart_id"]: Chart(Limits(r["center"], r["sigma"])) for r in rows}
        log.info("loaded %d charts", len(self.charts))

    async def handle(self, events: list[dict]) -> None:
        for e in events:
            key = (e["tool_id"], e["wafer_id"], e["step"])
            if e["name"] == "TraceData":
                for param, vals in e["payload"]["channels"].items():
                    self.buf[key][param].extend(vals)
                self.dt[key] = e["payload"]["dt"]
            elif e["name"] == "StepEnd" and key in self.buf:
                await self.step_end(e, self.buf.pop(key), self.dt.pop(key))
            elif e["name"] == "StepStart":
                self.buf.pop(key, None)  # a rework restarts the wafer

    async def step_end(self, e: dict, trace: dict[str, list[float]], dt: float) -> None:
        tool, wafer, step, lot = e["tool_id"], e["wafer_id"], e["step"], e["lot_id"]
        when = datetime.fromtimestamp(e["ts"], UTC)
        fired: list[tuple[str, str, float]] = []
        async with self.pool.acquire() as c:
            for param, vals in trace.items():
                s = summarize(np.asarray(vals), dt)
                await c.execute(
                    "INSERT INTO wafer_step_summary (wafer_id, step, tool_id, param, mean, std, max, slope, ts) "
                    "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) ON CONFLICT DO NOTHING",
                    wafer, step, tool, param, s["mean"], s["std"], s["max"], s["slope"], when)
                chart_id = f"{tool}:{step}:{param}:mean"
                chart = self.charts.get(chart_id) or await self.baseline(c, chart_id, tool, step, param)
                if chart is None:
                    continue
                for rule in chart.add(s["mean"]):
                    fired.append((chart_id, rule, s["mean"]))
            for chart_id, rule, value in fired:
                action = worst_action([rule])
                await c.execute(
                    "INSERT INTO violations (chart_id, tool_id, lot_id, wafer_id, rule, value, severity, action) "
                    "VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT DO NOTHING",
                    chart_id, tool, lot, wafer, rule, value, SEVERITY[action], action)
        if not fired:
            return
        rules = [r for _, r, _ in fired]
        action = worst_action(rules)
        chart_id, rule, _ = fired[0]
        log.warning("SPC violation %s on %s", rules, chart_id, extra={"lot_id": lot, "tool_id": tool,
                                                                       "wafer_id": wafer})
        if action in ("hold", "hold_pause"):
            r = await self.http.post(f"{API_URL}/holds", json={
                "lot_id": lot, "source": "SPC", "reason_code": f"{rule}:{chart_id}", "tool_id": tool,
                "evidence_ref": f"/charts/{chart_id}?wafer_id={wafer}"})
            latency = time.time() - e["ts"]
            log.warning("hold requested (%s) %.3fs after StepEnd", r.status_code, latency,
                        extra={"lot_id": lot, "tool_id": tool, "detect_latency_s": round(latency, 3)})
        if action == "hold_pause" and (tool, lot) not in self.paused:
            self.paused.add((tool, lot))
            hcack = await host_command(tool, "PAUSE")
            log.warning("PAUSE sent, S2F42 HCACK=%s", hcack, extra={"lot_id": lot, "tool_id": tool})

    async def baseline(self, c, chart_id: str, tool: str, step: str, param: str) -> Chart | None:
        xs = [r["mean"] for r in await c.fetch(
            "SELECT mean FROM wafer_step_summary WHERE tool_id=$1 AND step=$2 AND param=$3 ORDER BY ts LIMIT $4",
            tool, step, param, BASELINE_WAFERS)]
        if len(xs) < BASELINE_WAFERS:
            return None
        lim = Limits.from_baseline(xs)
        version = await c.fetchval("SELECT coalesce(max(version), 0) + 1 FROM control_limits WHERE chart_id=$1",
                                   chart_id)
        await c.execute(
            "INSERT INTO control_limits (chart_id, tool_id, step, param, center, sigma, ucl, lcl, version, n_baseline)"
            " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)",
            chart_id, tool, step, param, lim.center, lim.sigma, lim.ucl, lim.lcl, version, len(xs))
        log.info("control limits v%d for %s", version, chart_id, extra={"tool_id": tool})
        self.charts[chart_id] = Chart(lim)
        return None  # the baseline's last point is not judged against its own limits


async def main() -> None:
    pool = await db_pool()
    eng = Engine(pool)
    await eng.load()
    health = Health(8203, service="spc")
    log.info("SPC engine started")
    await consume("spc", eng.handle, health, log=log)


if __name__ == "__main__":
    asyncio.run(main())
