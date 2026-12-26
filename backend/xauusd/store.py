"""Immutable forecast and observed-outcome journal with checkpoint-scoped scores."""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc


def utc_datetime(value: str | datetime) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if dt.tzinfo is None:
        raise ValueError("A UTC-aware timestamp is required")
    return dt.astimezone(UTC)


def iso(value: str | datetime) -> str:
    return utc_datetime(value).isoformat()


class Store:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS forecasts (
          mode TEXT NOT NULL, candle_time TEXT NOT NULL, checkpoint INTEGER NOT NULL,
          bundle_digest TEXT NOT NULL, model_version TEXT NOT NULL,
          source_time TEXT NOT NULL, recorded_at TEXT NOT NULL,
          p_up REAL NOT NULL CHECK(p_up>=0 AND p_up<=1),
          p_brownian REAL NOT NULL CHECK(p_brownian>=0 AND p_brownian<=1),
          p_raw REAL NOT NULL, p_brownian_raw REAL NOT NULL,
          open_mid REAL NOT NULL, snapshot_json TEXT NOT NULL, quality TEXT NOT NULL,
          PRIMARY KEY(mode,candle_time,checkpoint,bundle_digest));
        CREATE TABLE IF NOT EXISTS outcomes (
          mode TEXT NOT NULL, candle_time TEXT NOT NULL, close_time TEXT NOT NULL,
          observed_at TEXT NOT NULL, open_mid REAL NOT NULL, close_mid REAL NOT NULL,
          y_up INTEGER NOT NULL CHECK(y_up IN (0,1)), quality TEXT NOT NULL,
          PRIMARY KEY(mode,candle_time));
        CREATE TABLE IF NOT EXISTS health (
          id INTEGER PRIMARY KEY, observed_at TEXT NOT NULL, mode TEXT NOT NULL,
          status TEXT NOT NULL, reason TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS forecasts_time ON forecasts(mode,candle_time,checkpoint);
        CREATE TABLE IF NOT EXISTS source_identity (mode TEXT PRIMARY KEY, feed_id TEXT NOT NULL);
        """)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def bind_source(self, mode: str, feed_id: str) -> None:
        """A forecast journal cannot silently combine outcomes from different brokers."""
        if not feed_id.strip():
            raise ValueError("A nonempty market-data feed identity is required")
        previous = self.db.execute("SELECT feed_id FROM source_identity WHERE mode=?", (mode,)).fetchone()
        if previous and previous["feed_id"] != feed_id:
            raise ValueError("Forecast journal feed identity changed; configure a separate database for this broker")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO source_identity VALUES (?,?)", (mode, feed_id))

    def save_forecast(self, item: dict[str, Any]) -> bool:
        checkpoint = int(item["checkpoint"])
        if checkpoint not in (1, 3, 5, 10, 14):
            raise ValueError("Unsupported checkpoint")
        candle = utc_datetime(item["candle_time"])
        source = utc_datetime(item["source_time"])
        recorded = utc_datetime(item.get("recorded_at", item["source_time"]))
        if source != candle + timedelta(minutes=checkpoint):
            raise ValueError("Forecast source_time must be its completed-minute boundary")
        if recorded < source:
            raise ValueError("Forecast cannot be recorded before its input is available")
        if item["mode"] == "live" and recorded > source + timedelta(seconds=10):
            raise ValueError("Late live checkpoint cannot be backfilled")
        for key in ("p_up", "p_brownian", "p_raw", "p_brownian_raw"):
            if not math.isfinite(float(item[key])) or not 0 <= float(item[key]) <= 1:
                raise ValueError(f"Invalid probability: {key}")
        if item.get("quality") != "OK":
            raise ValueError("Incomplete input must not be stored as a usable forecast")
        values = (item["mode"], iso(candle), checkpoint, item["bundle_digest"], item["model_version"],
                  iso(source), iso(recorded), float(item["p_up"]), float(item["p_brownian"]),
                  float(item["p_raw"]), float(item["p_brownian_raw"]), float(item["open_mid"]),
                  json.dumps(item.get("snapshot", {}), sort_keys=True, allow_nan=False), item["quality"])
        with self.db:
            result = self.db.execute("INSERT OR IGNORE INTO forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", values)
        return result.rowcount == 1

    def resolve(self, mode: str, candle_time: str | datetime, observed_at: str | datetime,
                open_mid: float, close_mid: float, quality: str = "OK") -> bool:
        candle = utc_datetime(candle_time)
        close = candle + timedelta(minutes=15)
        observed = utc_datetime(observed_at)
        if observed < close:
            raise ValueError("A candle outcome is unavailable before the close boundary")
        if quality != "OK" or not all(math.isfinite(v) and v > 0 for v in (open_mid, close_mid)):
            raise ValueError("Outcome requires complete positive midpoint prices")
        existing = self.db.execute("SELECT open_mid,close_mid FROM outcomes WHERE mode=? AND candle_time=?", (mode, iso(candle))).fetchone()
        if existing:
            if existing["open_mid"] != open_mid or existing["close_mid"] != close_mid:
                raise ValueError("A resolved outcome is immutable; investigate a feed revision")
            return False
        with self.db:
            self.db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?,?,?)", (mode, iso(candle), iso(close), iso(observed), open_mid, close_mid, int(close_mid >= open_mid), quality))
        return True

    def health(self, mode: str, status: str, reason: str, observed_at: str | datetime) -> None:
        previous = self.db.execute("SELECT status,reason FROM health WHERE mode=? ORDER BY id DESC LIMIT 1", (mode,)).fetchone()
        if previous and previous["status"] == status and previous["reason"] == reason:
            return
        with self.db:
            self.db.execute("INSERT INTO health(observed_at,mode,status,reason) VALUES (?,?,?,?)", (iso(observed_at), mode, status, reason))

    def history(self, mode: str, checkpoint: int | None = None, start: str | None = None,
                end: str | None = None, asof: str | datetime | None = None, limit: int | None = 500,
                bundle_digest: str | None = None) -> list[dict[str, Any]]:
        conditions = ["f.mode=?"]
        args: list[Any] = [mode]
        if checkpoint is not None:
            conditions.append("f.checkpoint=?")
            args.append(checkpoint)
        if start:
            conditions.append("f.candle_time>=?")
            args.append(iso(start if "T" in start else start + "T00:00:00+00:00"))
        if end:
            conditions.append("f.candle_time<?")
            endpoint = utc_datetime(end) if "T" in end else utc_datetime(end + "T00:00:00+00:00") + timedelta(days=1)
            args.append(iso(endpoint))
        if bundle_digest:
            conditions.append("f.bundle_digest=?")
            args.append(bundle_digest)
        if asof is not None:
            conditions.append("f.source_time<=?")
            args.append(iso(asof))
        available = iso(asof or datetime.now(UTC))
        query = """SELECT f.*,o.y_up,o.close_mid,o.observed_at AS outcome_observed_at FROM forecasts f
          LEFT JOIN outcomes o ON o.mode=f.mode AND o.candle_time=f.candle_time AND o.observed_at<=?
          WHERE """ + " AND ".join(conditions) + " ORDER BY f.source_time DESC,f.checkpoint DESC"
        values = [available] + args
        if limit is not None:
            query += " LIMIT ?"
            values.append(max(int(limit), 1))
        records = self.db.execute(query, values).fetchall()
        result = []
        for record in records:
            row = dict(record)
            row["snapshot"] = json.loads(row.pop("snapshot_json"))
            row["p_down"] = 1 - row["p_up"]
            row["direction"] = "Up" if row["p_up"] >= .5 else "Down"
            row["actual"] = None if row["y_up"] is None else ("Up" if row["y_up"] else "Down")
            row["correct"] = None if row["y_up"] is None else (int(row["p_up"] >= .5) == row["y_up"])
            result.append(row)
        return result

    def metrics(self, mode: str, checkpoint: int | None = None, start: str | None = None,
                end: str | None = None, asof: str | datetime | None = None,
                bundle_digest: str | None = None) -> list[dict[str, Any]]:
        rows = self.history(mode, checkpoint, start, end, asof, None, bundle_digest)
        metrics = []
        for k in ((checkpoint,) if checkpoint else (1, 3, 5, 10, 14)):
            group = [r for r in rows if r["checkpoint"] == k and r["y_up"] is not None]
            n = len(group)
            calibration = []
            for bucket in range(10):
                selected = [r for r in group if min(int(r["p_up"] * 10), 9) == bucket]
                if selected:
                    calibration.append({"bin": bucket, "count": len(selected), "mean_probability": sum(r["p_up"] for r in selected) / len(selected), "observed_frequency": sum(r["y_up"] for r in selected) / len(selected)})
            metrics.append({"checkpoint": k, "n": n,
                "accuracy": sum(r["correct"] for r in group) / n if n else None,
                "brier": sum((r["p_up"] - r["y_up"]) ** 2 for r in group) / n if n else None,
                "logloss": -sum(r["y_up"] * math.log(max(1e-12, r["p_up"])) + (1-r["y_up"]) * math.log(max(1e-12, 1-r["p_up"])) for r in group) / n if n else None,
                "brownian_brier": sum((r["p_brownian"] - r["y_up"]) ** 2 for r in group) / n if n else None,
                "mode": mode, "calibration": calibration})
        return metrics
