"""M5 inference service: LotEnd wafer maps -> CNN class + confidence per wafer -> WAFERMAP hold (FR-5.3/5.4)."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import torch

from .common import API_URL, DATA_DIR, MODEL_DIR, Health, consume, db_pool, get_logger
from .train import predict
from .wafermap import LABELS, MapStore, build_model

log = get_logger("classifier")


def load_model():
    ck = torch.load(Path(MODEL_DIR) / "wafermap_cnn.pt", map_location="cpu")
    model = build_model()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["version"], ck["threshold"]


async def main() -> None:
    torch.set_num_threads(2)
    pool = await db_pool()
    health = Health(8204, service="classifier")
    while not (Path(MODEL_DIR) / "wafermap_cnn.pt").exists():
        log.warning("no trained model yet (make train); waiting")
        health.tick(model="missing")
        await asyncio.sleep(30)
    model, version, threshold = load_model()
    maps = MapStore(Path(DATA_DIR) / "test_split.npz")
    http = httpx.AsyncClient(timeout=10)
    health.tick(model=version, threshold=threshold)
    log.info("model %s loaded, hold threshold %.2f", version, threshold)

    async def handle(events: list[dict]) -> None:
        for e in events:
            if e["name"] != "LotEnd" or e["payload"]["aborted"] or not e["payload"]["map_index"]:
                continue
            t0 = time.time()
            lot, tool, step, srcs = e["lot_id"], e["tool_id"], e["step"], e["payload"]["map_index"]
            wafers = [f"{lot}-{s:02d}" for s in range(1, len(srcs) + 1)]
            probs = predict(model, np.stack([maps.get(s) for s in srcs]))
            labels, conf = [LABELS[i] for i in probs.argmax(1)], probs.max(1)
            async with pool.acquire() as c, c.transaction():
                await c.executemany(
                    "INSERT INTO wafer_maps (wafer_id, step, tool_id, source_index, map_path) VALUES ($1,$2,$3,$4,$5) "
                    "ON CONFLICT DO NOTHING",
                    [(w, step, tool, s, f"test_split.npz#{s}") for w, s in zip(wafers, srcs, strict=True)])
                await c.executemany(
                    "INSERT INTO predictions (wafer_id, step, model_version, label, confidence) "
                    "VALUES ($1,$2,$3,$4,$5) ON CONFLICT DO NOTHING",
                    [(w, step, version, lab, float(p)) for w, lab, p in zip(wafers, labels, conf, strict=True)])
            bad = [(w, lab, p) for w, lab, p in zip(wafers, labels, conf, strict=True)
                   if lab != "none" and p >= threshold]
            log.info("classified %d wafers in %.2fs, %d defective", len(wafers), time.time() - t0, len(bad),
                     extra={"lot_id": lot, "tool_id": tool})
            if bad:
                label = Counter(lab for _, lab, _ in bad).most_common(1)[0][0]
                wafer = max((b for b in bad if b[1] == label), key=lambda b: b[2])[0]
                r = await http.post(f"{API_URL}/holds", json={
                    "lot_id": lot, "source": "WAFERMAP", "tool_id": tool,
                    "reason_code": f"{label}x{sum(b[1] == label for b in bad)}@{tool}",
                    "evidence_ref": f"/wafers/{wafer}/map.png?step={step}"})
                log.warning("WAFERMAP hold %s (%s) after %s", label, r.status_code, step,
                            extra={"lot_id": lot, "tool_id": tool})

    await consume("classifier", handle, health, batch=50, log=log)


if __name__ == "__main__":
    asyncio.run(main())
