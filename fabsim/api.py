"""M6 REST API (FastAPI): lots, holds (create / release with disposition), violations, predictions, maps."""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from . import mes
from .common import DATA_DIR, db_pool, get_logger
from .lot import IllegalTransition

log = get_logger("api")
state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state["pool"] = await db_pool()
    yield
    await state["pool"].close()


app = FastAPI(title="FabSim API", version="0.1.0", lifespan=lifespan,
              description="MES-lite lots and holds, SPC violations, wafer-map predictions.")


def pool():
    return state["pool"]


async def rows(sql: str, *args) -> list[dict]:
    async with pool().acquire() as c:
        return [dict(r) for r in await c.fetch(sql, *args)]


class LotsIn(BaseModel):
    count: int = Field(1, ge=1, le=100)
    product: str = "DRAM-A"


class HoldIn(BaseModel):
    lot_id: str
    source: Literal["SPC", "FDC", "WAFERMAP", "MANUAL"]
    reason_code: str = Field(min_length=1)
    evidence_ref: str | None = None
    tool_id: str | None = None
    user: str = "system"


class ReleaseIn(BaseModel):
    disposition: Literal["RELEASE", "REWORK", "SCRAP"]
    user: str = Field(min_length=1)
    comment: str = Field(min_length=1, description="required: engineers must say why")


class CommandIn(BaseModel):
    rcmd: Literal["PAUSE", "RESUME", "ABORT"]


@app.get("/health")
async def health() -> dict:
    async with pool().acquire() as c:
        await c.fetchval("SELECT 1")
    return {"status": "ok"}


@app.get("/tools")
async def tools() -> list[dict]:
    return await rows("SELECT t.*, l.lot_id AS current_lot FROM tools t LEFT JOIN lots l ON l.tool_id = t.tool_id "
                      "ORDER BY t.tool_id")


@app.post("/tools/{tool_id}/command")
async def tool_command(tool_id: str, c: CommandIn) -> dict:
    hcack = await mes.host_command(tool_id, c.rcmd)
    return {"tool_id": tool_id, "rcmd": c.rcmd, "hcack": hcack}


@app.get("/lots")
async def lots(state: str | None = None) -> list[dict]:
    return await rows("SELECT * FROM lots WHERE $1::text IS NULL OR state = $1 ORDER BY lot_id", state)


@app.post("/lots", status_code=201)
async def create_lots(body: LotsIn) -> dict:
    async with pool().acquire() as c:
        return {"lot_ids": await mes.create_lots(c, body.count, body.product)}


@app.get("/lots/{lot_id}")
async def lot(lot_id: str) -> dict:
    found = await rows("SELECT * FROM lots WHERE lot_id = $1", lot_id)
    if not found:
        raise HTTPException(404, "lot not found")
    return {**found[0],
            "holds": await rows("SELECT * FROM holds WHERE lot_id = $1 ORDER BY hold_id", lot_id),
            "genealogy": await rows("SELECT ws.* FROM wafer_steps ws JOIN wafers w USING (wafer_id) "
                                    "WHERE w.lot_id = $1 ORDER BY ws.wafer_id, ws.start_ts", lot_id)}


@app.get("/holds")
async def holds(state: str | None = None, lot_id: str | None = None) -> list[dict]:
    return await rows("SELECT * FROM holds WHERE ($1::text IS NULL OR state = $1) "
                      "AND ($2::text IS NULL OR lot_id = $2) ORDER BY hold_id", state, lot_id)


@app.post("/holds", status_code=201)
async def create_hold(h: HoldIn) -> dict:
    """FR-3.3 hold API. SPC/FDC/classifier call this; repeat detections on an open hold are de-duplicated."""
    try:
        async with pool().acquire() as c:
            hold_id, created = await mes.create_hold(c, h.lot_id, h.source, h.reason_code, h.evidence_ref,
                                                     h.tool_id, h.user)
    except mes.NotFound as e:
        raise HTTPException(404, f"lot {e} not found") from e
    except IllegalTransition as e:
        raise HTTPException(409, f"cannot hold lot: {e}") from e
    return {"hold_id": hold_id, "created": created}


@app.get("/holds/{hold_id}/audit")
async def hold_audit(hold_id: int) -> list[dict]:
    return await rows("SELECT * FROM hold_actions WHERE hold_id = $1 ORDER BY id", hold_id)


@app.post("/holds/{hold_id}/release")
async def release(hold_id: int, r: ReleaseIn) -> dict:
    """FR-3.4: only a person releases a hold, with a disposition and a comment."""
    try:
        async with pool().acquire() as c:
            out = await mes.release_hold(c, hold_id, r.disposition, r.user, r.comment)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except mes.NotFound as e:
        raise HTTPException(404, "hold not found") from e
    except IllegalTransition as e:
        raise HTTPException(409, str(e)) from e
    if out["tool_command"] and out["tool_id"]:
        out["hcack"] = await mes.host_command(out["tool_id"], out["tool_command"])
    return out


@app.get("/violations")
async def violations(lot_id: str | None = None, limit: int = 200) -> list[dict]:
    return await rows("SELECT * FROM violations WHERE $1::text IS NULL OR lot_id = $1 ORDER BY violation_id DESC "
                      "LIMIT $2", lot_id, limit)


@app.get("/predictions")
async def predictions(lot_id: str | None = None, label: str | None = None, limit: int = 500) -> list[dict]:
    return await rows(
        "SELECT p.*, m.tool_id, m.source_index FROM predictions p JOIN wafer_maps m USING (wafer_id, step) "
        "WHERE ($1::text IS NULL OR p.wafer_id LIKE $1 || '-%') AND ($2::text IS NULL OR p.label = $2) "
        "ORDER BY p.ts DESC LIMIT $3", lot_id, label, limit)


@app.get("/charts/{chart_id}")
async def chart(chart_id: str, limit: int = 100) -> dict:
    tool, step, param, _ = chart_id.split(":")
    lim = await rows("SELECT * FROM control_limits WHERE chart_id = $1 ORDER BY version DESC LIMIT 1", chart_id)
    pts = await rows("SELECT wafer_id, mean, ts FROM wafer_step_summary WHERE tool_id=$1 AND step=$2 AND param=$3 "
                     "ORDER BY ts DESC LIMIT $4", tool, step, param, limit)
    return {"chart_id": chart_id, "limits": lim[0] if lim else None, "points": pts[::-1],
            "violations": await rows("SELECT * FROM violations WHERE chart_id = $1 ORDER BY ts", chart_id)}


@cache
def _maps():
    from .wafermap import MapStore

    return MapStore(Path(DATA_DIR) / "test_split.npz")


PALETTE = np.array([[255, 255, 255], [64, 160, 80], [220, 40, 40]], dtype=np.uint8)  # off-wafer, good, bad die


@app.get("/wafers/{wafer_id}/map.png", responses={200: {"content": {"image/png": {}}}})
async def wafer_map(wafer_id: str, step: str | None = None) -> Response:
    """FR-6.3: the wafer map a classifier hold links to as evidence."""
    from PIL import Image

    found = await rows("SELECT source_index FROM wafer_maps WHERE wafer_id = $1 AND ($2::text IS NULL OR step = $2) "
                       "LIMIT 1", wafer_id, step)
    if not found:
        raise HTTPException(404, "no wafer map")
    img = Image.fromarray(PALETTE[_maps().get(found[0]["source_index"])]).resize((256, 256), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("API_PORT", "8000")), log_level="warning")


if __name__ == "__main__":
    main()
