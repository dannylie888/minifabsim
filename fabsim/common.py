"""Runtime plumbing shared by every service: env config, JSON logs, health endpoint, Redis Streams, DB."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://fabsim:fabsim@localhost:5432/fabsim")
API_URL = os.getenv("API_URL", "http://localhost:8000")
HOST_URL = os.getenv("HOST_URL", "http://localhost:8100")
EQUIPMENT_HOST = os.getenv("EQUIPMENT_HOST", "127.0.0.1")
SEED = int(os.getenv("SEED", "7"))
DATA_DIR = os.getenv("DATA_DIR", "data")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
STREAM = "fabsim:events"


# ---------- logging: one JSON object per line, lot_id/tool_id always present ----------
class JsonFormatter(logging.Formatter):
    _std = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}

    def format(self, r: logging.LogRecord) -> str:
        out = {"ts": round(r.created, 3), "level": r.levelname, "service": r.name, "msg": r.getMessage(),
               "lot_id": None, "tool_id": None}
        out.update({k: v for k, v in r.__dict__.items() if k not in self._std})
        if r.exc_info:
            out["exc"] = self.formatException(r.exc_info)
        return json.dumps(out, default=str)


def get_logger(name: str) -> logging.Logger:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), handlers=[h], force=True)
    logging.getLogger("secsgem").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return logging.getLogger(name)


# ---------- tiny HTTP server for health (and the simulator's control port) ----------
def serve_http(port: int, get: dict[str, Callable[[], Any]],
               post: dict[str, Callable[[dict], Any]] | None = None) -> None:
    post = post or {}

    class H(BaseHTTPRequestHandler):
        def _reply(self, code: int, body: Any) -> None:
            data = json.dumps(body, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            fn = get.get(self.path.split("?")[0])
            self._reply(200, fn()) if fn else self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            fn = post.get(self.path)
            if not fn:
                return self._reply(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._reply(200, fn(body))
            except (ValueError, KeyError, TypeError) as e:
                self._reply(400, {"error": str(e)})

        def log_message(self, *a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


class Health:
    """Heartbeat a consumer loop updates; /health reports stale if it stops ticking."""

    def __init__(self, port: int, **info: Any) -> None:
        self.last = time.time()
        self.info = info
        serve_http(port, {"/health": self.status})

    def tick(self, **info: Any) -> None:
        self.last = time.time()
        self.info.update(info)

    def status(self) -> dict:
        age = time.time() - self.last
        return {"status": "ok" if age < 30 else "stale", "heartbeat_age_s": round(age, 1), **self.info}


# ---------- Redis Streams: consumer groups, at-least-once ----------
async def redis_client():
    import redis.asyncio as aioredis

    return aioredis.from_url(REDIS_URL, decode_responses=True)


async def publish(r, event: dict) -> None:
    await r.xadd(STREAM, {"e": json.dumps(event)}, maxlen=2_000_000, approximate=True)


async def consume(group: str, handler: Callable[[list[dict]], Awaitable[None]], health: Health | None = None,
                  consumer: str = "c1", batch: int = 500, log: logging.Logger | None = None) -> None:
    """Read the event stream with a consumer group. Pending (unacked) messages are replayed first, so a
    crashed consumer resumes where it died. handler must be idempotent; messages are acked after it returns."""
    r = await redis_client()
    try:
        await r.xgroup_create(STREAM, group, id="0", mkstream=True)
    except Exception as e:  # BUSYGROUP: group already exists
        if "BUSYGROUP" not in str(e):
            raise
    cursor = "0"  # first drain our own pending entries, then switch to new ones
    while True:
        try:
            resp = await r.xreadgroup(group, consumer, {STREAM: cursor}, count=batch, block=1000)
        except Exception:
            if log:
                log.exception("redis read failed, retrying")
            await asyncio.sleep(1)
            continue
        msgs = resp[0][1] if resp else []
        if health:
            health.tick()
        if not msgs:
            if cursor == "0":
                cursor = ">"
            continue
        await handler([json.loads(f["e"]) for _, f in msgs])
        await r.xack(STREAM, group, *[mid for mid, _ in msgs])


# ---------- Postgres ----------
async def db_pool():
    import asyncpg

    for _ in range(60):
        try:
            return await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=5)
        except (OSError, asyncpg.PostgresError):
            await asyncio.sleep(1)
    raise RuntimeError("database not reachable")
