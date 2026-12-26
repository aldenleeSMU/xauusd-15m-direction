"""Point-in-time features shared by historical evaluation and replay.

Indexes are historical broker-clock *naive* timestamps. The application owns
the explicit UTC/broker-clock conversion. Do not localize these indexes here.
The current 15m high/low/close are never predictive inputs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtr

CHECKPOINTS = (1, 3, 5, 10, 14)
PRE_FEATURES = [
    "prev_body_bp", "prev_range_proxy_bp", "prev_close_location", "prev_spread_bps",
    *[f"prev_return_{n}_bp" for n in (1, 2, 4, 8, 16, 32, 96)],
    *[f"prev_vol_{n}_bp" for n in (4, 16, 32, 96, 384)],
    *[f"prev_up_fraction_{n}" for n in (4, 16, 32)],
    "previous_gap_minutes", "clock_sin", "clock_cos", "weekday_sin", "weekday_cos",
]
LIVE_FEATURES = PRE_FEATURES + [
    "elapsed_minutes", "remaining_minutes", "distance_from_open_bp",
    "current_abs_distance_bp", "live_ret1m_bp", "live_sigma60_bp",
    "live_spread_close_bp", "scaled_distance",
]


class DataIncomplete(ValueError):
    """Required historical input is unavailable or invalid."""


def _validate_index(frame: pd.DataFrame) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise DataIncomplete("Bars require a DatetimeIndex in broker-clock time")
    if frame.index.tz is not None:
        raise DataIncomplete("Feature indexes must be naive broker-clock timestamps")
    if frame.index.hasnans or frame.index.has_duplicates:
        raise DataIncomplete("Invalid or duplicate broker-clock timestamp")
    if not frame.index.is_monotonic_increasing:
        raise DataIncomplete("Bar timestamps must be sorted")


def load_bars(path: str | Path) -> pd.DataFrame:
    """Read the supplied combined bid/ask replay format without changing it."""
    frame = pd.read_csv(path)
    if "broker_time" not in frame:
        raise DataIncomplete(f"Missing broker_time in {path}")
    frame["broker_time"] = pd.to_datetime(frame["broker_time"], errors="raise")
    frame = frame.set_index("broker_time").sort_index()
    _validate_index(frame)
    _midpoints(frame, full="bid_High" in frame.columns)
    return frame


def _midpoints(frame: pd.DataFrame, *, full: bool) -> pd.DataFrame:
    _validate_index(frame)
    fields = ("Open", "High", "Low", "Close") if full else ("Open", "Close")
    required = [f"{side}_{field}" for side in ("bid", "ask") for field in fields]
    if missing := set(required).difference(frame.columns):
        raise DataIncomplete(f"Missing separate bid/ask prices: {sorted(missing)}")
    values = frame[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise DataIncomplete("Bid/ask prices must be finite and positive")
    for field in ("Open", "Close"):
        if (frame[f"ask_{field}"] < frame[f"bid_{field}"]).any():
            raise DataIncomplete(f"Negative {field.lower()} spread")
    if full:
        for side in ("bid", "ask"):
            if (frame[f"{side}_High"] < frame[[f"{side}_{p}" for p in ("Open", "Close", "Low")]].max(axis=1)).any():
                raise DataIncomplete(f"Invalid {side} high")
            if (frame[f"{side}_Low"] > frame[[f"{side}_{p}" for p in ("Open", "Close", "High")]].min(axis=1)).any():
                raise DataIncomplete(f"Invalid {side} low")
    result = frame.copy()
    for field in fields:
        result[f"mid_{field.lower()}"] = .5 * (result[f"bid_{field}"] + result[f"ask_{field}"])
    return result


def _pre_candle(bars: pd.DataFrame) -> pd.DataFrame:
    pre = _midpoints(bars, full=True)
    pre["close_spread_bps"] = 1e4 * (pre.ask_Close - pre.bid_Close) / pre.mid_close
    pre["y_up"] = (pre.mid_close >= pre.mid_open).astype("int8")
    pre["prev_body_bp"] = (1e4 * np.log(pre.mid_close / pre.mid_open)).shift(1)
    pre["prev_range_proxy_bp"] = (1e4 * (pre.mid_high - pre.mid_low) / pre.mid_close).shift(1)
    pre["prev_close_location"] = ((pre.mid_close - pre.mid_low) / (pre.mid_high - pre.mid_low).clip(lower=1e-8)).shift(1)
    pre["prev_spread_bps"] = pre.close_spread_bps.shift(1)
    logcc = np.log(pre.mid_close / pre.mid_close.shift(1))
    for n in (1, 2, 4, 8, 16, 32, 96):
        pre[f"prev_return_{n}_bp"] = 1e4 * np.log(pre.mid_close.shift(1) / pre.mid_close.shift(n + 1))
    for n in (4, 16, 32, 96, 384):
        pre[f"prev_vol_{n}_bp"] = 1e4 * logcc.shift(1).rolling(n, min_periods=n).std()
    for n in (4, 16, 32):
        pre[f"prev_up_fraction_{n}"] = pre.y_up.shift(1).rolling(n, min_periods=n).mean()
    # Intentionally shifted, matching the approved historical implementation.
    gap = pre.index.to_series().diff().dt.total_seconds().div(60)
    pre["previous_gap_minutes"] = gap.shift(1).fillna(15)
    minute_of_day = pre.index.hour * 60 + pre.index.minute
    pre["clock_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    pre["clock_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    pre["weekday_sin"] = np.sin(2 * np.pi * pre.index.dayofweek / 7)
    pre["weekday_cos"] = np.cos(2 * np.pi * pre.index.dayofweek / 7)
    pre[PRE_FEATURES] = pre[PRE_FEATURES].replace([np.inf, -np.inf], np.nan)
    return pre.dropna(subset=PRE_FEATURES).copy()


def _minute_features(bars: pd.DataFrame) -> pd.DataFrame:
    minute = _midpoints(bars, full=False)
    minute["ret1m"] = np.log(minute.mid_close / minute.mid_close.shift(1))
    step = minute.index.to_series().diff().dt.total_seconds().div(60)
    minute.loc[step.ne(1), "ret1m"] = np.nan
    minute["sigma60_bp"] = 1e4 * minute.ret1m.rolling(60, min_periods=50).std()
    minute["ret1m_bp"] = 1e4 * minute.ret1m
    minute["spread_close_bp"] = 1e4 * (minute.ask_Close - minute.bid_Close) / minute.mid_close
    return minute


def build_features(
    bars15: pd.DataFrame,
    bars1: pd.DataFrame,
    feature_order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Reproduce all surviving historical checkpoint rows, without imputation.

    This faithfully reproduces research gap handling; the live scheduler also
    applies stricter feed-completeness checks before permitting a forecast.
    """
    order = list(feature_order) if feature_order is not None else LIVE_FEATURES
    if order != LIVE_FEATURES:
        raise ValueError("Manifest feature order differs from approved notebook")
    pre, minute = _pre_candle(bars15), _minute_features(bars1)
    frames = []
    for k in CHECKPOINTS:
        times = pre.index + pd.Timedelta(minutes=k - 1)
        snap = minute[["mid_close", "ret1m_bp", "sigma60_bp", "spread_close_bp"]].reindex(times).copy()
        snap.index = pre.index
        z = pre[["y_up", "mid_open"] + PRE_FEATURES].join(snap.add_prefix("live_"))
        z["elapsed_minutes"], z["remaining_minutes"] = k, 15 - k
        z["distance_from_open_bp"] = 1e4 * np.log(z.live_mid_close / z.mid_open)
        z["current_abs_distance_bp"] = z.distance_from_open_bp.abs()
        z["scaled_distance"] = z.distance_from_open_bp / (z.live_sigma60_bp * np.sqrt(15 - k)).clip(lower=.05)
        z["p_brownian"] = ndtr(z.scaled_distance)
        z["candle_time"] = z.index
        z["source_bar_time"] = times
        z["forecast_time"] = z.index + pd.Timedelta(minutes=k)
        z = z.replace([np.inf, -np.inf], np.nan)
        frames.append(z.dropna(subset=["live_mid_close", "live_ret1m_bp", "live_sigma60_bp", "live_spread_close_bp", "p_brownian"] + PRE_FEATURES))
    return pd.concat(frames).sort_values(["candle_time", "elapsed_minutes"]).reset_index(drop=True)


def feature_row(
    bars15: pd.DataFrame, bars1: pd.DataFrame,
    candle_time: pd.Timestamp | str, k: int,
    feature_order: Sequence[str] | None = None,
) -> pd.Series:
    """Build one as-of checkpoint, excluding all future bars before calculation."""
    if k not in CHECKPOINTS:
        raise ValueError(f"Unsupported checkpoint: {k}")
    candle = pd.Timestamp(candle_time)
    source = candle + pd.Timedelta(minutes=k - 1)
    if candle not in bars15.index or source not in bars1.index:
        raise DataIncomplete("Candle open or completed checkpoint minute is missing")
    rows = build_features(bars15.loc[:candle], bars1.loc[:source], feature_order)
    selected = rows.loc[rows.candle_time.eq(candle) & rows.elapsed_minutes.eq(k)]
    if len(selected) != 1:
        raise DataIncomplete("Insufficient finite feature history for this checkpoint")
    return selected.iloc[0]
