"""Local-only HTTP and WebSocket delivery; no trade execution endpoints exist."""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import APP_ROOT, Settings
from .service import Engine
from .schemas import Forecast, Health, Metric, Snapshot


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        value = {"timestamp": datetime.now(timezone.utc).isoformat(), "level": record.levelname,
                 "logger": record.name, "message": record.getMessage()}
        for key in ("checkpoint", "source_time", "reason"):
            if hasattr(record, key):
                value[key] = getattr(record, key)
        if record.exc_info:
            value["exception"] = self.formatException(record.exc_info)
        return json.dumps(value)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("xauusd")
if not logger.handlers:
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class ReplayAction(BaseModel):
    action: Literal["play", "pause", "reset", "step"]
    speed: float | None = Field(default=None, ge=1, le=900)


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    chosen = settings or Settings.load()
    service = engine or Engine(chosen)

    async def loop() -> None:
        while True:
            try:
                await service.tick(datetime.now(timezone.utc))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("feed_cycle_failed")
                service.status = "FORECAST UNAVAILABLE"
                service.reason = f"Feed cycle failed: {type(exc).__name__}: {exc}"
                service.store.health(service.mode, service.status, service.reason, datetime.now(timezone.utc))
            await asyncio.sleep(chosen.poll_seconds)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            # No live endpoint can serve an inference before this parity gate finishes.
            await asyncio.to_thread(service.initialize)
        except Exception:
            logger.exception("startup_parity_or_model_gate_failed")
            service.close()
            raise
        task = asyncio.create_task(loop(), name="checkpoint-scheduler")
        app.state.engine = service
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            service.close()

    app = FastAPI(title="XAUUSD Direction Intelligence", version="1.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:8001", "http://localhost:8001", "http://127.0.0.1:8000", "http://localhost:8000"],
        allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.get("/api/state", response_model=Snapshot)
    async def state():
        return service.snapshot()

    @app.get("/api/health", response_model=Health)
    async def health():
        return {"status": service.status, "reason": service.reason, "mode": service.mode,
                "parity": service.parity, "asof": service.now.isoformat(), "feed_poll": service.feed_poll}

    @app.get("/api/history", response_model=list[Forecast])
    async def history(mode: Literal["live", "replay"] | None = None,
                      checkpoint: int | None = Query(default=None), start: str | None = None,
                      end: str | None = None, limit: int = Query(default=500, ge=1, le=10000)):
        if checkpoint is not None and checkpoint not in (1,3,5,10,14):
            raise HTTPException(422, "Checkpoint must be 1, 3, 5, 10 or 14")
        try:
            return service.history(mode=mode, checkpoint=checkpoint, start=start, end=end, limit=limit)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/metrics", response_model=list[Metric])
    async def metrics(mode: Literal["live", "replay"] | None = None,
                      checkpoint: int | None = None, start: str | None = None, end: str | None = None):
        if checkpoint is not None and checkpoint not in (1,3,5,10,14):
            raise HTTPException(422, "Checkpoint must be 1, 3, 5, 10 or 14")
        try:
            return service.metrics(mode=mode, checkpoint=checkpoint, start=start, end=end)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/replay", response_model=Snapshot)
    async def replay(action: ReplayAction):
        try:
            service.replay_control(action.action, action.speed)
            return service.snapshot()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.websocket("/ws")
    async def websocket(socket: WebSocket):
        origin = socket.headers.get("origin")
        if origin and origin not in {"http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:8001", "http://localhost:8001", "http://127.0.0.1:8000", "http://localhost:8000"}:
            await socket.close(code=1008)
            return
        await socket.accept()
        try:
            await socket.send_json(service.snapshot())
            while True:
                try:
                    message = await asyncio.wait_for(socket.receive(), timeout=chosen.poll_seconds)
                    if message["type"] == "websocket.disconnect":
                        return
                except asyncio.TimeoutError:
                    await socket.send_json(service.snapshot())
        except (WebSocketDisconnect, RuntimeError):
            return

    static_root = APP_ROOT / "frontend" / "dist"
    if static_root.is_dir():
        assets = static_root / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/")
        async def frontend():
            return FileResponse(static_root / "index.html")

        @app.get("/favicon.svg")
        async def favicon():
            path = static_root / "favicon.svg"
            if not path.is_file():
                raise HTTPException(404)
            return FileResponse(path)

    return app


# Run via uvicorn xauusd.api:create_app --factory to keep imports side-effect free.
