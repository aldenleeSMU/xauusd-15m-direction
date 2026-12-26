"""Read-only MT5 tick feed. OHLC is always aggregated separately by quote side."""
from __future__ import annotations

import importlib
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
UTC = timezone.utc
PRICE_COLUMNS = [f"{s}_{f}" for s in ("bid", "ask") for f in ("Open", "High", "Low", "Close")]


class BrokerClock:
    """UTC is canonical; broker wall clock exists only at the feature boundary.

    Evidence must independently cover both seasonal offsets. A flag alone cannot
    establish historical vendor parity. Ambiguous local timestamps fail closed.
    """

    def __init__(self, timezone_name="Europe/Helsinki", verified=False, evidence=None):
        self.timezone_name = timezone_name
        self.zone = ZoneInfo(timezone_name)
        self.verified = False
        self.verification_reason = "Historical broker UTC/DST mapping has not been verified"
        offsets = set()
        try:
            for item in evidence or []:
                utc = pd.Timestamp(item["utc"])
                if utc.tzinfo is None:
                    raise ValueError("Evidence UTC timestamp must include an offset")
                expected = pd.Timestamp(item["broker_time"])
                mapped = self.to_broker(utc.to_pydatetime())
                tolerance = float(item.get("tolerance_seconds", 0))
                if not np.isfinite(tolerance) or not 0 <= tolerance <= 5:
                    raise ValueError("Clock evidence tolerance_seconds must be between 0 and 5")
                if expected.tzinfo is not None or abs((pd.Timestamp(mapped) - expected).total_seconds()) > tolerance:
                    raise ValueError("Clock evidence does not match selected IANA timezone")
                offsets.add(utc.tz_convert(timezone_name).utcoffset().total_seconds())
            if verified and {7200, 10800}.issubset(offsets):
                self.verified = True
                self.verification_reason = "Winter and summer EET/EEST mapping evidence matched"
        except (ValueError, KeyError, TypeError) as exc:
            self.verification_reason = str(exc)

    def to_broker(self, utc: datetime) -> datetime:
        if utc.tzinfo is None:
            raise ValueError("UTC input must be timezone-aware")
        return utc.astimezone(self.zone).replace(tzinfo=None)

    def to_utc(self, broker: datetime) -> datetime:
        stamp = pd.Timestamp(broker)
        if stamp.tzinfo is not None:
            raise ValueError("Broker wall-clock input must be naive")
        # pandas rejects the repeated hour and the nonexistent spring hour.
        return stamp.tz_localize(self.timezone_name, ambiguous="raise", nonexistent="raise").tz_convert("UTC").to_pydatetime()


class SourceClock:
    """Decode a terminal's source wall clock independently of model features.

    ``new_york_close`` means New York civil time plus seven hours: UTC+2 in
    US winter and UTC+3 in US summer. Its transition dates differ from EET/EEST.
    The default ``iana`` preserves the earlier explicit timezone behavior.
    """

    def __init__(self, mode="iana", timezone_name="Europe/Helsinki"):
        if mode not in ("iana", "new_york_close"):
            raise ValueError("mt5_source_clock must be iana or new_york_close")
        self.mode = mode
        self.timezone_name = "America/New_York" if mode == "new_york_close" else timezone_name
        self.zone = ZoneInfo(self.timezone_name)
        self.shift = timedelta(hours=7) if mode == "new_york_close" else timedelta(0)

    def to_broker(self, utc: datetime) -> datetime:
        if utc.tzinfo is None:
            raise ValueError("UTC input must be timezone-aware")
        return utc.astimezone(self.zone).replace(tzinfo=None) + self.shift

    def to_utc(self, source: datetime) -> datetime:
        stamp = pd.Timestamp(source)
        if stamp.tzinfo is not None:
            raise ValueError("Source wall-clock input must be naive")
        stamp = stamp - self.shift
        return stamp.tz_localize(self.timezone_name, ambiguous="raise", nonexistent="raise").tz_convert("UTC").to_pydatetime()

    def decode_index(self, encoded: pd.DatetimeIndex) -> pd.DatetimeIndex:
        wall = pd.DatetimeIndex(encoded)
        if wall.tz is not None:
            wall = wall.tz_localize(None)
        return (wall - self.shift).tz_localize(self.timezone_name, ambiguous="raise", nonexistent="raise").tz_convert("UTC")

    def from_utc_index(self, utc: pd.DatetimeIndex) -> pd.DatetimeIndex:
        if utc.tz is None:
            raise ValueError("UTC index must be timezone-aware")
        return utc.tz_convert(self.timezone_name).tz_localize(None) + self.shift


def session_minutes(index: pd.DatetimeIndex, *, session_clock: SourceClock,
                    feature_clock: BrokerClock, schedule: dict) -> pd.DatetimeIndex:
    """Select only explicitly configured regular-session minutes; never fill data.

    Both the schedule and source clock must be independently qualified. Unknown
    holiday closures remain missing input and fail validation. Opening/closing
    partial buckets retain their actual first/last quotes.
    """
    weekdays = schedule.get("weekdays", [0, 1, 2, 3, 4])
    if not weekdays or any(isinstance(day, bool) or day not in range(7) for day in weekdays):
        raise ValueError("market_session weekdays must be integers 0..6")
    def clock_minute(value):
        try:
            hour, minute = map(int, str(value).split(":"))
        except (ValueError, TypeError) as exc:
            raise ValueError("market_session open/close must be HH:MM") from exc
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            raise ValueError("market_session open/close must be valid HH:MM")
        return hour * 60 + minute
    opening, closing = clock_minute(schedule["open"]), clock_minute(schedule["close"])
    if opening >= closing:
        raise ValueError("market_session requires an intraday open before close")
    def opened(source):
        minute = source.hour * 60 + source.minute
        return np.isin(source.dayofweek, weekdays) & (minute >= opening) & (minute < closing)
    utc = index.tz_localize(feature_clock.timezone_name, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    invalid = utc.isna()
    if invalid.any():
        # A repeated feature-clock hour may be ignored only after proving BOTH
        # possible UTC folds are closed in the explicit source-session calendar.
        # Spring nonexistent wall minutes have no UTC observation to require.
        for fold in (True, False):
            candidate = index[invalid].tz_localize(feature_clock.timezone_name, ambiguous=fold,
                                                  nonexistent="NaT").tz_convert("UTC")
            if opened(session_clock.from_utc_index(candidate)).any():
                raise ValueError("Ambiguous feature-clock hour intersects the configured market session")
    mask = opened(session_clock.from_utc_index(utc)) & ~invalid
    return index[mask]


def ticks_to_bars(ticks: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """ticks.index is UTC; use side extrema, never extrema of tick midpoints."""
    if ticks.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.DatetimeIndex([], tz="UTC"))
    if not isinstance(ticks.index, pd.DatetimeIndex) or ticks.index.tz is None:
        raise ValueError("Tick timestamps must be UTC-aware")
    if ticks.index.has_duplicates:
        # Multiple quotes at the same millisecond are valid; stable order matters.
        ticks = ticks.sort_index(kind="stable")
    if (not np.isfinite(ticks[["bid", "ask"]].to_numpy()).all()
            or (ticks[["bid", "ask"]] <= 0).any().any() or (ticks.ask < ticks.bid).any()):
        raise ValueError("Invalid or crossed quotes")
    frames = []
    for side in ("bid", "ask"):
        part = ticks[side].resample(f"{minutes}min", origin="epoch").ohlc().dropna()
        part.columns = [f"{side}_{c.title()}" for c in part.columns]
        frames.append(part)
    return pd.concat(frames, axis=1)[PRICE_COLUMNS]


def validate_history(bars15: pd.DataFrame, bars1: pd.DataFrame, candle, checkpoint: int,
                     max_jump_bp=150.0, *, session_clock: SourceClock | None = None,
                     session_schedule: dict | None = None,
                     feature_clock: BrokerClock | None = None) -> tuple[bool, str]:
    """Operational checks supplement the exact research calculations."""
    start = pd.Timestamp(candle)
    if start.minute % 15 or start.second or checkpoint not in (1, 3, 5, 10, 14):
        return False, "Checkpoint is not aligned to the 15-minute broker clock"
    previous = bars15.loc[bars15.index < start]
    if len(previous) < 385:
        return False, "Need at least 385 complete 15-minute bid/ask candles for warm-up"
    window_start = previous.tail(385).index[0]
    if session_schedule is not None:
        if session_clock is None or feature_clock is None:
            return False, "Session-aware validation requires separate source and feature clocks"
        try:
            expected_window = session_minutes(pd.date_range(window_start, start, freq="min", inclusive="left"),
                                             session_clock=session_clock, feature_clock=feature_clock,
                                             schedule=session_schedule)
        except (ValueError, KeyError) as exc:
            return False, f"Invalid market session configuration: {exc}"
        if not expected_window.isin(bars1.index).all():
            return False, "Missing expected in-session minute in historical warm-up"
        if not expected_window.floor("15min").unique().isin(previous.index).all():
            return False, "Missing expected in-session 15-minute candle in historical warm-up"
    minute_buckets = bars1.loc[(bars1.index >= window_start) & (bars1.index < start)].index.floor("15min").unique()
    if not minute_buckets.isin(previous.index).all():
        return False, "Missing historical 15-minute candle despite available minute observations"
    # A 15m OHLC made from a partial minute sequence is not a complete candle.
    for candle_start, candle_row in previous.tail(385).iterrows():
        expected = pd.date_range(candle_start, periods=15, freq="min")
        if session_schedule is not None:
            if session_clock is None or feature_clock is None:
                return False, "Session-aware validation requires separate source and feature clocks"
            try:
                expected = session_minutes(expected, session_clock=session_clock,
                                           feature_clock=feature_clock, schedule=session_schedule)
            except (ValueError, KeyError) as exc:
                return False, f"Invalid market session configuration: {exc}"
            actual = bars1.index[(bars1.index >= candle_start) & (bars1.index < candle_start + pd.Timedelta(minutes=15))]
            if not len(expected) or not actual.isin(expected).all():
                return False, f"Quotes outside the configured market session at {candle_start}"
        if not expected.isin(bars1.index).all():
            return False, f"Incomplete historical bid/ask candle at {candle_start}"
        minute_rows = bars1.loc[expected]
        for side in ("bid", "ask"):
            if (abs(candle_row[f"{side}_Open"] - minute_rows.iloc[0][f"{side}_Open"]) > 1e-8
                    or abs(candle_row[f"{side}_Close"] - minute_rows.iloc[-1][f"{side}_Close"]) > 1e-8):
                return False, f"Inconsistent 1m/15m {side} candle at {candle_start}"
    required = pd.date_range(start, periods=checkpoint, freq="min")
    if not required.isin(bars1.index).all():
        return False, "Missing complete minute in the active candle"
    # The 60-minute volatility window permits 10 NaNs in the notebook, but live
    # forecasts require continuous recent input, except documented session gaps.
    recent = bars1.loc[bars1.index <= required[-1]].tail(61)
    if len(recent) < 61 or not recent.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=1)).all():
        return False, "DATA INCOMPLETE: require 61 consecutive recent minute bars after a gap"
    mid = (recent.bid_Close + recent.ask_Close) / 2
    jumps = (1e4 * np.log(mid / mid.shift())).abs()
    if jumps.max() > max_jump_bp:
        return False, "Price-feed discontinuity exceeds configured limit"
    return True, "Complete bid/ask history"


class MT5Feed:
    """Persist tick-derived bars locally; never call order or account APIs.

    Warm-up is fetched in bounded one-hour UTC chunks. Terminal rates (bid-only)
    are deliberately not used. Missing ticks leave missing minutes.
    """

    def __init__(self, config: dict, api=None):
        self.config = config
        self.api = api
        self.clock = BrokerClock(config.get("broker_timezone", "Europe/Helsinki"),
                                 config.get("clock_verified", False), config.get("clock_evidence", []))
        self.source_clock = SourceClock(config.get("mt5_source_clock", "iana"),
                                       config.get("mt5_source_timezone", self.clock.timezone_name))
        self.timestamp_convention = config.get("mt5_timestamp_convention", "utc")
        if self.timestamp_convention not in ("utc", "broker_wall"):
            raise ValueError("mt5_timestamp_convention must be utc or broker_wall")
        if self.timestamp_convention == "broker_wall" and config.get("tick_timestamp_offset_minutes", 0):
            raise ValueError("Do not combine broker-wall DST conversion with a fixed source offset")
        self.symbol = None
        self.connected = False
        self.cursor = None
        self.warmup_end = None
        self.last_error = None
        cache = Path(config.get("tick_cache_path", "data/tick_bars.sqlite3"))
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS bars (period INTEGER, stamp INTEGER, payload TEXT, PRIMARY KEY(period,stamp))")
        self.db.execute("CREATE TABLE IF NOT EXISTS feed_meta (key TEXT PRIMARY KEY,value TEXT)")
        saved = self.db.execute("SELECT value FROM feed_meta WHERE key='cursor'").fetchone()
        identity = self.db.execute("SELECT value FROM feed_meta WHERE key='identity'").fetchone()
        self._saved_identity = identity[0] if identity else None
        if saved:
            self.cursor = datetime.fromisoformat(saved[0]).replace(microsecond=0)

    def _connect(self):
        if self.api is None:
            self.api = importlib.import_module("MetaTrader5")
        kwargs = {"timeout": 5000}
        if self.config.get("mt5_terminal_path"):
            kwargs["path"] = self.config["mt5_terminal_path"]
        if not self.api.initialize(**kwargs):
            raise ConnectionError(f"MT5 initialize failed: {self.api.last_error()}")
        info = self.api.terminal_info()
        if info is None or not info.connected:
            raise ConnectionError("MT5 terminal is disconnected")
        configured = self.config.get("mt5_symbol")
        symbols = self.api.symbols_get() or []
        candidates = [s.name for s in symbols if "XAUUSD" in s.name.upper().replace("/", "")]
        if configured:
            if configured not in [s.name for s in symbols]:
                raise ValueError(f"Configured symbol {configured} is not available")
            symbol = configured
        elif len(candidates) == 1:
            symbol = candidates[0]
        else:
            raise ValueError(f"Select mt5_symbol explicitly; discovered {candidates}")
        if not self.api.symbol_select(symbol, True):
            raise ConnectionError(f"Cannot select {symbol}")
        self.symbol = symbol
        identity = f"{self.config.get('broker_feed_id','unqualified')}|{getattr(info,'data_path','')}|{symbol}|{self.timestamp_convention}|feature:{self.clock.timezone_name}|source:{self.source_clock.mode}:{self.source_clock.timezone_name}|{self.config.get('tick_timestamp_offset_minutes',0)}"
        if self._saved_identity and identity != self._saved_identity:
            raise ValueError("Feed identity changed; configure a new tick_cache_path to isolate broker history")
        self.db.execute("INSERT OR REPLACE INTO feed_meta VALUES ('identity',?)", (identity,))
        self.db.commit()
        self.connected = True

    def _save_ticks(self, ticks: pd.DataFrame):
        import json
        for period in (1, 15):
            bars = ticks_to_bars(ticks, period)
            for stamp, row in bars.iterrows():
                key = int(stamp.timestamp())
                previous = self.db.execute("SELECT payload FROM bars WHERE period=? AND stamp=?", (period, key)).fetchone()
                value = row.to_dict()
                if previous:
                    old = json.loads(previous[0])
                    for side in ("bid", "ask"):
                        value[f"{side}_Open"] = old[f"{side}_Open"]
                        value[f"{side}_High"] = max(old[f"{side}_High"], value[f"{side}_High"])
                        value[f"{side}_Low"] = min(old[f"{side}_Low"], value[f"{side}_Low"])
                self.db.execute("INSERT OR REPLACE INTO bars VALUES (?,?,?)", (period, key, json.dumps(value)))

    def _decode_stamp(self, source: datetime) -> datetime:
        if self.timestamp_convention == "broker_wall":
            return self.source_clock.to_utc(source.replace(tzinfo=None))
        return source - timedelta(minutes=self.config.get("tick_timestamp_offset_minutes", 0))

    def _encode_stamp(self, utc: datetime) -> datetime:
        if self.timestamp_convention == "broker_wall":
            return self.source_clock.to_broker(utc).replace(tzinfo=UTC)
        return utc + timedelta(minutes=self.config.get("tick_timestamp_offset_minutes", 0))

    def _bars(self, period, now):
        import json
        # Bound inference work while retaining more than the longest 384-bar lag.
        limit = 700 if period == 15 else 15000
        rows = self.db.execute("SELECT stamp,payload FROM (SELECT stamp,payload FROM bars WHERE period=? AND stamp<=? ORDER BY stamp DESC LIMIT ?) ORDER BY stamp", (period, int(now.timestamp()), limit)).fetchall()
        if not rows:
            return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.DatetimeIndex([]))
        utc = pd.to_datetime([r[0] for r in rows], unit="s", utc=True)
        local = utc.tz_convert(self.clock.timezone_name).tz_localize(None)
        if local.has_duplicates:
            raise ValueError("Ambiguous repeated broker-clock candle during DST transition")
        return pd.DataFrame([json.loads(r[1]) for r in rows], index=local)[PRICE_COLUMNS]

    def poll(self, now: datetime) -> dict:
        # Native date bounds are documented in seconds. Keep half-open query
        # ranges and the coverage watermark at exact UTC seconds.
        now = now.astimezone(UTC).replace(microsecond=0)
        result = {"status": "DISCONNECTED", "reason": None, "symbol": self.symbol, "quote": None,
                  "bars15": pd.DataFrame(), "bars1": pd.DataFrame()}
        try:
            if not self.connected:
                self._connect()
            info = self.api.terminal_info()
            if info is None or not info.connected:
                raise ConnectionError("MT5 session lost; reconnecting on next poll")
            tick = self.api.symbol_info_tick(self.symbol)
            if tick is None:
                raise ConnectionError("No XAUUSD quote available")
            source_time = self._decode_stamp(datetime.fromtimestamp(tick.time_msc / 1000, UTC))
            age = (now - source_time).total_seconds()
            if not np.isfinite([tick.bid,tick.ask]).all() or tick.bid <= 0 or tick.ask < tick.bid:
                raise ValueError("Invalid bid/ask quote")
            if age < -5:
                raise ValueError("Feed timestamp is in the future; verify MT5 source UTC mapping")
            result.update(symbol=self.symbol, quote={"bid": tick.bid, "ask": tick.ask, "mid": (tick.bid+tick.ask)/2,
                          "spread": tick.ask-tick.bid, "timestamp": source_time.isoformat()})
            if self.cursor is None:
                self.cursor = (now - timedelta(days=self.config.get("warmup_days", 14))).replace(minute=0, second=0, microsecond=0)
            # A persisted cursor guarantees no skipped range across reconnects.
            for _ in range(self.config.get("warmup_chunks_per_poll", 4)):
                if self.cursor >= now:
                    break
                end = min(now, self.cursor + timedelta(hours=1))
                query_start, query_end = self._encode_stamp(self.cursor), self._encode_stamp(end)
                repeated_hour = query_end <= query_start
                if repeated_hour:
                    # A closed Sunday transition can advance after proving the
                    # entire ambiguous wall hour contains no ticks. If it has
                    # observations, the source cannot distinguish the two folds.
                    query_end = query_start + timedelta(hours=1)
                raw = self.api.copy_ticks_range(self.symbol, query_start, query_end, self.api.COPY_TICKS_ALL)
                if raw is None:
                    raise ConnectionError(f"Tick history unavailable: {self.api.last_error()}")
                if len(raw):
                    if repeated_hour:
                        raise ValueError("Ambiguous MT5 broker-wall ticks at DST transition; require audited UTC tick history")
                    frame = pd.DataFrame(raw)
                    stamps = pd.DatetimeIndex(pd.to_datetime(frame.time_msc, unit="ms", utc=True))
                    if self.timestamp_convention == "broker_wall":
                        stamps = self.source_clock.decode_index(stamps)
                    else:
                        stamps = stamps - timedelta(minutes=self.config.get("tick_timestamp_offset_minutes", 0))
                    frame.index = pd.DatetimeIndex(stamps)
                    frame = frame.loc[(frame.index >= self.cursor) & (frame.index < end)]
                    self._save_ticks(frame[["bid", "ask"]])
                self.cursor = end
                self.db.execute("INSERT OR REPLACE INTO feed_meta VALUES ('cursor',?)", (self.cursor.isoformat(),))
                self.db.commit()
            result["bars15"] = self._bars(15, now)
            result["bars1"] = self._bars(1, now)
            result["history_through_utc"] = self.cursor.isoformat()
            if age > self.config.get("stale_seconds", 30):
                result.update(status="STALE", reason=f"Last quote is {age:.0f}s old; market may be closed")
            elif (now-self.cursor).total_seconds() > 2:
                result.update(status="DATA_INCOMPLETE", reason=f"Loading bid/ask tick history; cursor {self.cursor.isoformat()}")
            else:
                result.update(status="CONNECTED", reason=self.clock.verification_reason)
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            result["reason"] = str(exc)
            log.warning("mt5_feed_unavailable", extra={"reason": str(exc)})
        return result

    def close(self):
        if self.api is not None:
            self.api.shutdown()
        self.connected = False
        self.db.close()


def _mt5_worker(connection, config):
    """Only this owned child process loads the blocking native terminal bridge."""
    feed = None
    try:
        feed = MT5Feed(config)
        while True:
            action, value = connection.recv()
            if action == "close":
                break
            connection.send(feed.poll(value))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send({"status":"DISCONNECTED", "reason":str(exc), "quote":None,
                             "bars15":pd.DataFrame(), "bars1":pd.DataFrame()})
        except (EOFError, BrokenPipeError):
            pass
    finally:
        if feed:
            feed.close()
        connection.close()


class MT5WorkerFeed:
    """Bound native MT5 hangs, including initialize ignoring its own timeout."""
    def __init__(self, config):
        self.config = config
        self.clock = BrokerClock(config.get("broker_timezone", "Europe/Helsinki"),
                                 config.get("clock_verified", False), config.get("clock_evidence", []))
        self.source_clock = SourceClock(config.get("mt5_source_clock", "iana"),
                                       config.get("mt5_source_timezone", self.clock.timezone_name))
        self.process = None
        self.connection = None

    def _stop(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=2)
            self.process.close()
        if self.connection is not None:
            self.connection.close()
        self.process = self.connection = None

    def poll(self, now):
        import multiprocessing
        unavailable = {"status":"DISCONNECTED", "symbol":self.config.get("mt5_symbol"), "quote":None,
                       "bars15":pd.DataFrame(), "bars1":pd.DataFrame()}
        try:
            if self.process is None or not self.process.is_alive():
                self._stop()
                ctx = multiprocessing.get_context("spawn")
                parent, child = ctx.Pipe()
                self.connection = parent
                self.process = ctx.Process(target=_mt5_worker, args=(child,self.config), daemon=True)
                self.process.start()
                child.close()
            self.connection.send(("poll", now))
            if not self.connection.poll(float(self.config.get("mt5_timeout_seconds", 15))):
                raise TimeoutError("MT5 native bridge did not respond; terminal may be inaccessible. Retrying with a new read-only bridge.")
            return self.connection.recv()
        except (OSError, EOFError, TimeoutError) as exc:
            self._stop()
            return {**unavailable, "reason":str(exc)}

    def close(self):
        if self.connection is not None:
            try:
                self.connection.send(("close",None))
                self.process.join(timeout=1)
            except (OSError, EOFError):
                pass
        self._stop()
