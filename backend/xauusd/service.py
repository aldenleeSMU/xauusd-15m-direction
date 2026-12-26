"""Checkpoint scheduler. Historical rows are sliced at each observation boundary."""
from __future__ import annotations

import csv
import hashlib
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from .config import APP_ROOT, Settings
from .features import build_features, load_bars
from .model import ModelBundle
from .parity import verify_parity
from .store import Store, iso

UTC = timezone.utc
CHECKPOINTS = (1, 3, 5, 10, 14)
log = logging.getLogger("xauusd.service")


def midpoint(row: pd.Series, field: str) -> float:
    return .5 * (float(row[f"bid_{field}"]) + float(row[f"ask_{field}"]))


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class Engine:
    def __init__(self, settings: Settings, feed: Any = None):
        self.settings = settings
        self.mode = settings.mode
        self.store = Store(settings.database)
        self.feed = feed
        self.model: ModelBundle | None = None
        self.parity: dict[str, Any] = {"status": "PENDING"}
        self.bundle_digest = ""
        self.status = "FORECAST UNAVAILABLE"
        self.reason = "Initializing model and historical parity checks"
        self.quote: dict[str, Any] | None = None
        self.symbol = "XAUUSD"
        self.now = datetime.now(UTC)
        self.bars15 = pd.DataFrame()
        self.bars1 = pd.DataFrame()
        self.research: list[dict[str, Any]] = []
        self.playing = False
        self.speed = settings.replay_speed
        self.last_wall: datetime | None = None
        self.last_checkpoint: tuple[datetime, int] | None = None
        self._checkpoint_issue: str | None = None
        self._history_validated = False
        self.replay_start: datetime | None = None
        self.replay_end: datetime | None = None
        self.events: list[datetime] = []
        self.processed_until: datetime | None = None
        self._source15 = pd.DataFrame()
        self._source1 = pd.DataFrame()
        self.feed_poll = {"phase": "idle", "started_at": None, "finished_at": None, "duration_seconds": None}

    def initialize(self) -> None:
        from .feed import BrokerClock
        self.parity = verify_parity(self.settings.bundle_dir)
        self.parity["status"] = "PASS"
        self.model = ModelBundle(self.settings.bundle_dir)
        if self.mode == "live" and self.model.manifest.get("synthetic"):
            raise ValueError("Synthetic demo bundles are replay-only")
        self.bundle_digest = hashlib.sha256((self.settings.bundle_dir / "model_manifest.json").read_bytes()).hexdigest()
        for name in ("final_2026_scores.csv", "final_2026_uncertainty.csv", "final_2026_monthly_stability.csv"):
            path = APP_ROOT / "results" / name if self.model.manifest.get("synthetic") else self.settings.bundle_dir / name
            if path.exists():
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    self.research.extend({**row, "source": name, "performance_type": "historical-research"} for row in csv.DictReader(stream))
        self.clock = BrokerClock(self.settings.broker_timezone, self.settings.timezone_verified)
        if self.mode == "live":
            from .feed import MT5WorkerFeed
            feed_id = self.settings.raw.get("broker_feed_id")
            if feed_id:
                self.store.bind_source("live", str(feed_id))
            self.feed = self.feed or MT5WorkerFeed(self.settings.raw)
            self.clock = self.feed.clock
            self.status = "FORECAST UNAVAILABLE"
            self.reason = "Waiting for validated MT5 bid/ask tick history and clock mapping"
            return
        self._source15 = load_bars(self.settings.bundle_dir / "replay_15m_bidask.csv")
        self._source1 = load_bars(self.settings.bundle_dir / "replay_1m_bidask.csv")
        golden = pd.read_csv(self.settings.bundle_dir / "golden_predictions.csv")
        start_broker = pd.Timestamp(self.settings.replay_start or golden["candle_time"].min())
        self.replay_start = self.clock.to_utc(start_broker.to_pydatetime())
        self.replay_end = self.clock.to_utc((self._source15.index.max() + pd.Timedelta(minutes=15)).to_pydatetime())
        self.events = sorted({self.clock.to_utc((c + pd.Timedelta(minutes=k)).to_pydatetime())
                              for c in self._source15.index if c >= start_broker.floor("15min")
                              for k in (*CHECKPOINTS, 15)
                              if self.clock.to_utc((c + pd.Timedelta(minutes=k)).to_pydatetime()) >= self.replay_start})
        self.now = self.replay_start
        self.processed_until = self.replay_start - timedelta(microseconds=1)
        # Seed only already observed checkpoints, using the same event path as playback.
        self.advance(min(self.replay_start + timedelta(minutes=5), self.replay_end))

    def _observed(self, at: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
        broker = pd.Timestamp(self.clock.to_broker(at))
        start = broker.floor("15min")
        minute = self._source1.loc[self._source1.index + pd.Timedelta(minutes=1) <= broker].copy()
        bars = self._source15.loc[self._source15.index < start].copy()
        # Construct a partial candle from observed minute endpoints only. Current final OHLC is never read.
        current = minute.loc[(minute.index >= start) & (minute.index < start + pd.Timedelta(minutes=15))]
        if len(current):
            partial: dict[str, float] = {}
            for side in ("bid", "ask"):
                partial[f"{side}_Open"] = float(current.iloc[0][f"{side}_Open"])
                partial[f"{side}_Close"] = float(current.iloc[-1][f"{side}_Close"])
                partial[f"{side}_High"] = max(float(current[f"{side}_Open"].max()), float(current[f"{side}_Close"].max()))
                partial[f"{side}_Low"] = min(float(current[f"{side}_Open"].min()), float(current[f"{side}_Close"].min()))
            bars = pd.concat([bars, pd.DataFrame([partial], index=pd.DatetimeIndex([start], name=bars.index.name))])
        return bars, minute

    def _quote_from_minutes(self, minute: pd.DataFrame) -> dict[str, Any] | None:
        if minute.empty:
            return None
        row = minute.iloc[-1]
        bid, ask = float(row.bid_Close), float(row.ask_Close)
        stamp = self.clock.to_utc((minute.index[-1] + pd.Timedelta(minutes=1)).to_pydatetime())
        return {"bid": bid, "ask": ask, "mid": .5*(bid+ask), "spread": ask-bid, "timestamp": iso(stamp)}

    def _features_at(self, bars15: pd.DataFrame, bars1: pd.DataFrame, start: pd.Timestamp, k: int) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model has not been initialized")
        expected = pd.date_range(start, periods=k, freq="min")
        if not expected.isin(bars1.index).all():
            raise ValueError("Missing complete minute in the active candle")
        if start not in bars15.index:
            raise ValueError("Active candle opening midpoint is unavailable")
        if len(bars15) < 386:
            raise ValueError("At least 385 completed 15-minute bars are required for warm-up")
        # Enforce the timestamp boundary even if an adapter accidentally returns later rows.
        bars15 = bars15.loc[bars15.index <= start]
        bars1 = bars1.loc[bars1.index < start + pd.Timedelta(minutes=k)]
        if self.mode == "live":
            from .feed import validate_history
            valid, reason = validate_history(
                bars15, bars1, start, k,
                max_jump_bp=float(self.settings.raw.get("max_jump_bp", 150)),
                session_clock=getattr(self.feed, "source_clock", None),
                feature_clock=self.clock,
                session_schedule=self.settings.raw.get("market_session"),
            )
            if not valid:
                raise ValueError(reason)
        frame = build_features(bars15, bars1, self.model.features)
        if "candle_time" not in frame.columns:
            frame = frame.reset_index()
        selected = frame.loc[(pd.to_datetime(frame["candle_time"]) == start) & frame["elapsed_minutes"].eq(k)].copy()
        if len(selected) != 1 or selected[self.model.features].isna().any().any():
            raise ValueError("Required checkpoint feature history is incomplete")
        return selected

    def forecast(self, at: datetime, bars15: pd.DataFrame, bars1: pd.DataFrame) -> None:
        broker = pd.Timestamp(self.clock.to_broker(at))
        start = broker.floor("15min")
        elapsed = (broker - start).total_seconds() / 60
        k = int(elapsed)
        if k not in CHECKPOINTS or abs(elapsed-k) > 1e-8:
            return
        candle_utc = self.clock.to_utc(start.to_pydatetime())
        try:
            frame = self._features_at(bars15, bars1, start, k)
            predicted = self.model.predict(frame).iloc[0]
            open_mid = midpoint(bars15.loc[start], "Open")
            snapshot_row = bars1.loc[start + pd.Timedelta(minutes=k-1)]
            input_snapshot = {"bid_open": float(bars15.loc[start, "bid_Open"]), "ask_open": float(bars15.loc[start, "ask_Open"]),
                "bid_close": float(snapshot_row.bid_Close), "ask_close": float(snapshot_row.ask_Close),
                "mid": midpoint(snapshot_row, "Close"), "bar_start_broker": str(start + pd.Timedelta(minutes=k-1)),
                "features": clean({name: float(frame.iloc[0][name]) for name in self.model.features})}
            input_snapshot["feed_id"] = self.settings.raw.get("broker_feed_id") if self.mode == "live" else "supplied-historical-replay"
            self.store.save_forecast({"mode": self.mode, "candle_time": candle_utc, "checkpoint": k,
                "bundle_digest": self.bundle_digest, "model_version": self.model.manifest["version"],
                "source_time": at, "recorded_at": self.now if self.mode == "live" else at,
                "p_up": float(predicted.p_ml_cal), "p_brownian": float(predicted.p_base_cal),
                "p_raw": float(predicted.p_ml_raw), "p_brownian_raw": float(predicted.p_base_raw),
                "open_mid": open_mid, "snapshot": input_snapshot, "quality": "OK"})
            self.status = "READY" if self.mode == "live" else "REPLAY"
            self.reason = "Latest forecast uses completed minute bars at its displayed timestamp"
            self._checkpoint_issue = None
            self._history_validated = True
        except (ValueError, KeyError, IndexError) as exc:
            self.status = "DATA INCOMPLETE"
            self.reason = str(exc)
            self._checkpoint_issue = str(exc)
            log.warning("checkpoint_unavailable", extra={"checkpoint": k, "source_time": iso(at), "reason": str(exc)})

    def _resolve_available(self, bars15: pd.DataFrame, bars1: pd.DataFrame, at: datetime) -> None:
        broker = pd.Timestamp(self.clock.to_broker(at))
        history = self.store.history(self.mode, asof=at, limit=None, bundle_digest=self.bundle_digest)
        pending = {r["candle_time"] for r in history if r["actual"] is None}
        for stamp in pending:
            utc = datetime.fromisoformat(stamp)
            start = pd.Timestamp(self.clock.to_broker(utc))
            if start + pd.Timedelta(minutes=15) > broker or start not in bars15.index:
                continue
            expected = pd.date_range(start, periods=15, freq="min")
            if self.mode == "live" and self.settings.raw.get("market_session") is not None:
                from .feed import session_minutes
                source_clock = getattr(self.feed, "source_clock", None)
                if source_clock is None:
                    self.store.health(self.mode, "DATA INCOMPLETE", f"Outcome withheld: source session clock unavailable at {stamp}", at)
                    continue
                try:
                    expected = session_minutes(expected, session_clock=source_clock,
                                               feature_clock=self.clock,
                                               schedule=self.settings.raw["market_session"])
                except (ValueError, KeyError) as exc:
                    self.store.health(self.mode, "DATA INCOMPLETE", f"Outcome withheld: invalid session calendar at {stamp}: {exc}", at)
                    continue
                observed = bars1.index[(bars1.index >= start) & (bars1.index < start + pd.Timedelta(minutes=15))]
                if not len(expected) or not observed.isin(expected).all():
                    self.store.health(self.mode, "DATA INCOMPLETE", f"Outcome withheld: quotes outside configured session at {stamp}", at)
                    continue
            if not expected.isin(bars1.index).all():
                self.store.health(self.mode, "DATA INCOMPLETE", f"Outcome withheld: missing minute at {stamp}", at)
                continue
            row = bars15.loc[start]
            if self.mode == "live":
                minutes = bars1.loc[expected]
                consistent = all(
                    abs(float(row[f"{side}_Open"]) - float(minutes.iloc[0][f"{side}_Open"])) <= 1e-8
                    and abs(float(row[f"{side}_Close"]) - float(minutes.iloc[-1][f"{side}_Close"])) <= 1e-8
                    for side in ("bid", "ask")
                )
                if not consistent:
                    self.store.health(self.mode, "DATA INCOMPLETE", f"Outcome withheld: inconsistent 1m/15m prices at {stamp}", at)
                    continue
            self.store.resolve(self.mode, utc, at, midpoint(row, "Open"), midpoint(row, "Close"))

    def advance(self, target: datetime) -> None:
        if self.mode != "replay" or self.replay_end is None:
            return
        target = min(max(target, self.replay_start), self.replay_end)
        for event in self.events:
            if self.processed_until < event <= target:
                self.now = event
                bars15, bars1 = self._observed(event)
                self.forecast(event, bars15, bars1)
                self._resolve_available(bars15, bars1, event)
        self.processed_until = target
        self.now = target
        self.bars15, self.bars1 = self._observed(target)
        self.quote = self._quote_from_minutes(self.bars1)
        if self.status == "FORECAST UNAVAILABLE":
            self.status = "REPLAY"
            self.reason = "Historical bid/ask fixture playback; clock mapping is provisional and does not qualify a live feed"
        if target >= self.replay_end:
            self.playing = False
        self.store.health(self.mode, self.status, self.reason, target)

    def replay_control(self, action: str, speed: float | None = None) -> None:
        if self.mode != "replay":
            raise ValueError("Replay controls are unavailable in live mode")
        if speed is not None:
            if not 1 <= speed <= 900:
                raise ValueError("Replay speed must be between 1 and 900 simulated seconds per second")
            self.speed = float(speed)
        if action == "play":
            self.playing = True
        elif action == "pause":
            self.playing = False
        elif action == "step":
            self.playing = False
            next_event = next((t for t in self.events if t > self.now), self.replay_end)
            self.advance(next_event)
        elif action == "reset":
            self.playing = False
            self.now = self.replay_start
            self.processed_until = self.replay_start - timedelta(microseconds=1)
            self.last_checkpoint = None
            self.advance(self.replay_start)
        else:
            raise ValueError("Unknown replay action")
        self.last_wall = None

    async def tick(self, wall: datetime) -> None:
        if self.mode == "replay":
            if self.playing and self.last_wall:
                self.advance(self.now + timedelta(seconds=max(0, (wall-self.last_wall).total_seconds()) * self.speed))
            self.last_wall = wall
            return
        import asyncio
        started = time.perf_counter()
        self.feed_poll = {"phase": "polling", "started_at": iso(wall), "finished_at": None, "duration_seconds": None}
        try:
            feed_state = await asyncio.to_thread(self.feed.poll, wall)
        except Exception:
            self.feed_poll = {**self.feed_poll, "phase": "failed", "finished_at": iso(datetime.now(UTC))}
            raise
        # Polling may spend seconds warming up history; never stamp a late inference as on-time.
        duration=max(0, time.perf_counter()-started)
        self.now = wall + timedelta(seconds=duration)
        self.feed_poll = {**self.feed_poll, "phase": "complete", "finished_at": iso(self.now), "duration_seconds": duration}
        watermark_raw = feed_state.get("history_through_utc")
        watermark = datetime.fromisoformat(watermark_raw.replace("Z", "+00:00")) if isinstance(watermark_raw, str) else watermark_raw
        # Adapters must declare which UTC interval is completely downloaded.
        # Absence of a watermark cannot authorize a live forecast or outcome.
        covered_through = min(watermark, self.now) if watermark is not None and watermark.tzinfo is not None else None
        self.quote = feed_state.get("quote")
        self.symbol = feed_state.get("symbol") or self.symbol
        self.bars15 = feed_state.get("bars15", pd.DataFrame())
        self.bars1 = feed_state.get("bars1", pd.DataFrame())
        if not self.bars1.empty:
            complete_before = pd.Timestamp(self.clock.to_broker(covered_through or wall)).floor("min")
            self.bars1 = self.bars1.loc[self.bars1.index < complete_before]
        self.status = feed_state.get("status", "DISCONNECTED")
        self.reason = feed_state.get("reason", "MT5 feed unavailable")
        if self.status == "CONNECTED":
            if covered_through is None:
                self.status = "DATA INCOMPLETE"
                self.reason = "Feed has not supplied a complete tick-history watermark"
            elif self.bars15.empty or self.bars1.empty:
                self.status = "DATA INCOMPLETE"
                self.reason = "No complete bid/ask history is available yet"
            elif not self.settings.timezone_verified or not self.clock.verified:
                self.status = "FORECAST UNAVAILABLE"
                self.reason = self.clock.verification_reason
            else:
                broker = pd.Timestamp(self.clock.to_broker(self.now))
                start = broker.floor("15min")
                try:
                    self.clock.to_utc(start.to_pydatetime())
                except Exception as exc:
                    self.status = "FORECAST UNAVAILABLE"
                    self.reason = f"Ambiguous or invalid broker clock boundary: {exc}"
                    self.store.health(self.mode, self.status, self.reason, self.now)
                    return
                seconds = (broker-start).total_seconds()
                k = int(seconds // 60)
                checkpoint_id = (start.to_pydatetime(), k)
                if k in CHECKPOINTS and seconds-k*60 <= self.settings.live_checkpoint_grace_seconds and checkpoint_id != self.last_checkpoint:
                    self.last_checkpoint = checkpoint_id
                    source = self.clock.to_utc((start+pd.Timedelta(minutes=k)).to_pydatetime())
                    if covered_through >= source:
                        self.forecast(source, self.bars15, self.bars1)
                    else:
                        # Retry within the grace interval once this boundary is fully downloaded.
                        self.last_checkpoint = None
                        self.status = "DATA INCOMPLETE"
                        self.reason = "Checkpoint tick history is not yet complete through its boundary"
                elif self.status == "CONNECTED":
                    self.status = "DATA INCOMPLETE" if self._checkpoint_issue or not self._history_validated else "READY"
                    self.reason = self._checkpoint_issue or ("Waiting for history validation at the next checkpoint" if not self._history_validated else "Waiting for next completed-minute checkpoint; displayed forecast remains timestamped")
                self._resolve_available(self.bars15.loc[self.bars15.index + pd.Timedelta(minutes=15) <= pd.Timestamp(self.clock.to_broker(covered_through))], self.bars1, self.now)
        self.store.health(self.mode, self.status, self.reason, self.now)

    def history(self, **filters: Any) -> list[dict[str, Any]]:
        mode = filters.pop("mode", None) or self.mode
        asof = datetime.now(UTC) if mode == "live" and self.mode == "replay" else self.now
        return self.store.history(mode, asof=asof, bundle_digest=self.bundle_digest, **filters)

    def metrics(self, **filters: Any) -> list[dict[str, Any]]:
        mode = filters.pop("mode", None) or self.mode
        asof = datetime.now(UTC) if mode == "live" and self.mode == "replay" else self.now
        return self.store.metrics(mode, asof=asof, bundle_digest=self.bundle_digest, **filters)

    def snapshot(self) -> dict[str, Any]:
        broker = pd.Timestamp(self.clock.to_broker(self.now))
        start = broker.floor("15min")
        try:
            candle_utc = self.clock.to_utc(start.to_pydatetime())
        except Exception as exc:
            candle_utc = None
            self.status = "FORECAST UNAVAILABLE"
            self.reason = f"Ambiguous or invalid broker clock boundary: {exc}"
        history = self.history(limit=500)
        current = [r for r in history if candle_utc is not None and r["candle_time"] == iso(candle_utc)]
        elapsed = (broker-start).total_seconds()/60
        candle = None
        if candle_utc is not None and start in self.bars15.index:
            candle = {"time": iso(candle_utc), "time_broker": str(start), "open": midpoint(self.bars15.loc[start], "Open"),
                "mid": self.quote["mid"] if self.quote else None, "elapsed_minutes": elapsed,
                "remaining_seconds": max(0, 900 - (broker-start).total_seconds())}
        chart = []
        for stamp, row in self.bars15.tail(80).iterrows():
            try:
                stamp_utc = self.clock.to_utc(stamp.to_pydatetime())
            except Exception:
                continue
            chart.append({"time": iso(stamp_utc),
                **{name.lower(): midpoint(row, name) for name in ("Open", "High", "Low", "Close")},
                "complete": stamp + pd.Timedelta(minutes=15) <= broker})
        timeline = [{"checkpoint": k, "primary": k in (5,10),
            "state": "complete" if any(r["checkpoint"] == k for r in current) else ("unavailable" if elapsed >= k else "pending"),
            "forecast": next((r for r in current if r["checkpoint"] == k), None)} for k in CHECKPOINTS]
        return clean({"mode": self.mode, "asof": iso(self.now), "status": self.status, "reason": self.reason,
            "feed_poll": self.feed_poll,
            "parity": self.parity, "model": {"name": self.model.manifest["model_name"], "version": self.model.manifest["version"], "digest": self.bundle_digest},
            "symbol": self.symbol, "quote": self.quote, "candle": candle, "chart": chart, "timeline": timeline,
            "latest": current[0] if current else None, "history": history[:100], "metrics": self.metrics(), "research": self.research,
            "clock": {"timezone": self.settings.broker_timezone, "verified": self.clock.verified,
                "source_clock": self.settings.raw.get("mt5_source_clock", "iana"),
                "qualification": self.settings.raw.get("clock_qualification"),
                "note": "Clock alignment is distinct from broker price parity and live prediction accuracy"},
            "chart_note": "Replay current-candle range uses observed minute Open/Close endpoints; completed candles use supplied separate bid/ask OHLC" if self.mode == "replay" else "Separate bid/ask tick OHLC midpoint",
            "replay": {"playing": self.playing, "speed": self.speed, "time": iso(self.now), "start": self.replay_start, "end": self.replay_end}})

    def close(self) -> None:
        if self.feed:
            self.feed.close()
        self.store.close()
