"""Empirically qualified terminal source time is distinct from feature time."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from xauusd.feed import BrokerClock, MT5Feed, SourceClock, session_minutes, validate_history

UTC = timezone.utc
SCHEDULE = {"weekdays": [0, 1, 2, 3, 4], "open": "01:05", "close": "23:55"}


@pytest.mark.parametrize("utc,source_hour,feature_hour", [
    ("2026-10-23T10:00:00Z", 13, 13),
    ("2026-10-26T10:00:00Z", 13, 12),
    ("2026-10-30T10:00:00Z", 13, 12),
    ("2026-11-02T10:00:00Z", 12, 12),
    ("2026-03-06T10:00:00Z", 12, 12),
    ("2026-03-09T10:00:00Z", 13, 12),
    ("2026-03-30T10:00:00Z", 13, 13),
])
def test_independent_source_and_feature_dst_rules(utc, source_hour, feature_hour):
    stamp = pd.Timestamp(utc).to_pydatetime()
    source, feature = SourceClock("new_york_close"), BrokerClock()
    assert source.to_broker(stamp).hour == source_hour
    assert feature.to_broker(stamp).hour == feature_hour
    assert source.to_utc(source.to_broker(stamp)) == stamp
    encoded = pd.DatetimeIndex([source.to_broker(stamp)]).tz_localize("UTC")
    assert source.decode_index(encoded)[0] == stamp


def test_source_ambiguity_uses_us_transition_not_eu_transition():
    source = SourceClock("new_york_close")
    # Source wall = New York civil +7h. US repeated hour is 08:xx, not EET 03:xx.
    with pytest.raises(Exception):
        source.to_utc(datetime(2026, 11, 1, 8, 30))
    with pytest.raises(Exception):
        source.to_utc(datetime(2026, 3, 8, 9, 30))
    assert source.to_utc(datetime(2026, 10, 25, 8, 30)) == datetime(2026, 10, 25, 5, 30, tzinfo=UTC)


def test_default_iana_source_mode_preserves_existing_configuration(tmp_path):
    feed = MT5Feed({"tick_cache_path": str(tmp_path / "default.db"), "mt5_timestamp_convention": "broker_wall"})
    stamp = datetime(2026, 10, 27, 10, tzinfo=UTC)
    assert feed._encode_stamp(stamp).hour == 12
    assert feed._decode_stamp(feed._encode_stamp(stamp)) == stamp
    feed.close()
    feed = MT5Feed({"tick_cache_path": str(tmp_path / "us.db"), "mt5_timestamp_convention": "broker_wall", "mt5_source_clock": "new_york_close"})
    assert feed._encode_stamp(stamp).hour == 13
    assert feed._decode_stamp(feed._encode_stamp(stamp)) == stamp
    feed.close()


def test_clock_capture_tolerance_accepts_measured_latency_with_a_hard_bound():
    evidence = [
        {"utc": "2026-10-13T22:00:00Z", "broker_time": "2026-10-14T01:00:00.250", "tolerance_seconds": 3},
        {"utc": "2026-10-27T07:00:00Z", "broker_time": "2026-10-27T09:00:00.250", "tolerance_seconds": 3},
    ]
    assert BrokerClock("Europe/Helsinki", True, evidence).verified
    assert not BrokerClock("Europe/Helsinki", True, [{**x, "tolerance_seconds": 5.01} for x in evidence]).verified
    assert not BrokerClock("Europe/Helsinki", True, [{**x, "tolerance_seconds": -1} for x in evidence]).verified
    # Exact comparison remains the default; timestamps are never rounded to pretend zero latency.
    assert not BrokerClock("Europe/Helsinki", True, [{k:v for k,v in x.items() if k != "tolerance_seconds"} for x in evidence]).verified


def scheduled_history():
    source, feature = SourceClock("new_york_close"), BrokerClock()
    utc = pd.date_range("2026-10-15", "2026-10-27 10:05", freq="min", tz="UTC")
    source_index = source.from_utc_index(utc)
    source_minutes = source_index.hour * 60 + source_index.minute
    opened = (source_index.dayofweek < 5) & (source_minutes >= 65) & (source_minutes < 1435)
    feature_index = utc[opened].tz_convert(feature.timezone_name).tz_localize(None)
    price = 4000 + np.arange(len(feature_index)) * .001
    minute = pd.DataFrame({"bid_Open": price, "bid_Close": price+.001,
                           "ask_Open": price+.2, "ask_Close": price+.201}, index=feature_index)
    bars = pd.DataFrame(index=minute.resample("15min").first().dropna().index)
    for side in ("bid", "ask"):
        bars[f"{side}_Open"] = minute[f"{side}_Open"].resample("15min").first()
        bars[f"{side}_Close"] = minute[f"{side}_Close"].resample("15min").last()
        bars[f"{side}_High"] = minute[f"{side}_Close"].resample("15min").max()
        bars[f"{side}_Low"] = minute[f"{side}_Open"].resample("15min").min()
    return bars, minute, pd.Timestamp("2026-10-27 12:00"), source, feature


def test_verified_session_edge_minutes_are_not_fabricated_or_permanent_gaps():
    bars, minute, candle, source, feature = scheduled_history()
    assert not validate_history(bars, minute, candle, 5)[0]
    args = {"session_clock": source, "feature_clock": feature, "session_schedule": SCHEDULE}
    assert validate_history(bars, minute, candle, 5, **args)[0]
    # Raw source opens01:05, while model EET features open00:05 in the mismatch week.
    edge = pd.date_range("2026-10-27 00:00", periods=15, freq="min")
    expected = session_minutes(edge, session_clock=source, feature_clock=feature, schedule=SCHEDULE)
    assert list(expected.minute) == list(range(5, 15))
    assert "2026-10-27 00:00" not in minute.index
    # Unexpected missing in-session data still invalidates warm-up.
    missing = minute.index[minute.index < candle][-400]
    assert not validate_history(bars, minute.drop(missing), candle, 5, **args)[0]
    # An entire absent quarter-hour cannot masquerade as a normal session gap.
    missing_bucket = bars.index[bars.index < candle][-100]
    removed = minute.loc[minute.index.floor("15min") != missing_bucket]
    assert not validate_history(bars.drop(missing_bucket), removed, candle, 5, **args)[0]
    # Active-candle checkpoint semantics are strict even at the opening partial bucket.
    assert not validate_history(bars, minute, pd.Timestamp("2026-10-27 00:00"), 5, **args)[0]


def test_source_rejects_unknown_clock_modes_and_naive_utc():
    with pytest.raises(ValueError):
        SourceClock("fixed_180")
    with pytest.raises(ValueError):
        SourceClock("new_york_close").to_broker(datetime(2026, 10, 27, 10))
