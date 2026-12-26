"""Explicit local application configuration. No credentials are accepted or stored."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_ROOT = APP_ROOT / "runtime"


@dataclass(frozen=True)
class Settings:
    mode: str = "replay"
    bundle_dir: Path = APP_ROOT / "model_bundle"
    database: Path = RUNTIME_ROOT / "forecasts.sqlite3"
    broker_timezone: str = "Europe/Helsinki"
    timezone_verified: bool = False
    replay_start: str | None = None
    replay_speed: float = 60.0
    stale_seconds: float = 15.0
    poll_seconds: float = 1.0
    live_checkpoint_grace_seconds: float = 5.0
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        config_path = Path(path or os.environ.get("XAUUSD_CONFIG", APP_ROOT / "config.json"))
        raw = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.exists() else {}
        if any(k in raw for k in ("password", "login", "account", "broker_password")):
            raise ValueError("Credentials do not belong in prediction configuration; use your running terminal session")
        mode = raw.get("mode", "replay")
        if mode not in ("replay", "live"):
            raise ValueError("mode must be replay or live")
        def local_path(key: str, default: Path) -> Path:
            value = Path(os.path.expandvars(str(raw.get(key, default)))).expanduser()
            return value.resolve() if value.is_absolute() else (config_path.parent / value).resolve()
        raw["tick_cache_path"] = str(local_path("tick_cache_path", RUNTIME_ROOT / "mt5_tick_bars.sqlite3"))
        return cls(
            mode=mode,
            bundle_dir=local_path("bundle_dir", APP_ROOT / "model_bundle"),
            database=local_path("database", RUNTIME_ROOT / "forecasts.sqlite3"),
            broker_timezone=raw.get("broker_timezone", "Europe/Helsinki"),
            timezone_verified=bool(raw.get("clock_verified", raw.get("timezone_verified", False))),
            replay_start=raw.get("replay_start"),
            replay_speed=float(raw.get("replay_speed", 60)),
            stale_seconds=float(raw.get("stale_seconds", 15)),
            poll_seconds=max(.25, float(raw.get("poll_seconds", 1))),
            live_checkpoint_grace_seconds=max(0, min(10, float(raw.get("live_checkpoint_grace_seconds", 5)))),
            raw=raw,
        )
