from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from xauusd.feed import BrokerClock, MT5Feed, ticks_to_bars, validate_history


def test_side_extrema_are_not_tick_midpoint_extrema():
    ticks = pd.DataFrame({"bid": [100., 99., 101.], "ask": [110., 113., 102.]},
                         index=pd.date_range("2026-01-01", periods=3, freq="s", tz="UTC"))
    bar = ticks_to_bars(ticks, 15).iloc[0]
    assert (bar.bid_High + bar.ask_High)/2 == 107
    assert ((ticks.bid+ticks.ask)/2).max() == 106
    assert bar.bid_Open == 100 and bar.ask_Close == 102


def test_clock_requires_both_seasons_and_checks_evidence():
    evidence = [{"utc": "2026-01-05T10:00:00Z", "broker_time": "2026-01-05T12:00:00"},
                {"utc": "2026-07-06T10:00:00Z", "broker_time": "2026-07-06T13:00:00"}]
    clock = BrokerClock("Europe/Helsinki", True, evidence)
    assert clock.verified
    assert not BrokerClock("Europe/Helsinki", True, evidence[:1]).verified
    assert not BrokerClock("Europe/Helsinki", True, [{"utc": "2026-01-05T10:00:00Z", "broker_time": "2026-01-05T13:00:00"}]).verified
    for utc in (datetime(2026, 3, 29, 0, 59, tzinfo=timezone.utc), datetime(2026, 3, 29, 1, 0, tzinfo=timezone.utc)):
        assert clock.to_utc(clock.to_broker(utc)) == utc
    for wall in (datetime(2026, 3, 29, 3, 30), datetime(2026, 10, 25, 3, 30)):
        with pytest.raises(Exception):
            clock.to_utc(wall)


def test_reject_naive_utc_and_crossed_quotes():
    with pytest.raises(ValueError):
        BrokerClock().to_broker(datetime(2026, 1, 1))
    ticks = pd.DataFrame({"bid": [101.], "ask": [100.]}, index=pd.date_range("2026-01-01", periods=1, tz="UTC"))
    with pytest.raises(ValueError):
        ticks_to_bars(ticks, 1)
    for invalid in (np.nan, np.inf):
        ticks.loc[ticks.index[0],"bid"] = invalid
        with pytest.raises(ValueError):
            ticks_to_bars(ticks, 1)


def history():
    idx = pd.date_range("2026-10-01", periods=386*15+5, freq="min")
    p = np.arange(len(idx))*.001 + 4000
    b = pd.DataFrame({"bid_Open": p, "bid_Close": p+.001, "ask_Open": p+.2, "ask_Close": p+.201}, index=idx)
    a = pd.DataFrame(index=b.resample("15min").first().index)
    for side in ("bid", "ask"):
        a[f"{side}_Open"] = b[f"{side}_Open"].resample("15min").first()
        a[f"{side}_Close"] = b[f"{side}_Close"].resample("15min").last()
        a[f"{side}_High"] = a[f"{side}_Close"]
        a[f"{side}_Low"] = a[f"{side}_Open"]
    return a, b, a.index[-1]


def test_missing_minutes_discontinuity_and_boundary():
    a,b,c = history()
    assert validate_history(a,b,c,5)[0]
    assert not validate_history(a,b.drop(c+pd.Timedelta(minutes=2)),c,5)[0]
    assert not validate_history(a,b.drop(b.index[30]),c,5)[0]
    assert not validate_history(a.drop(a.index[100]),b,c,5)[0]
    assert not validate_history(a,b,c+pd.Timedelta(seconds=1),5)[0]
    bad=b.copy()
    bad.loc[c,"bid_Close"] *= 1.1
    bad.loc[c,"ask_Close"] *= 1.1
    assert not validate_history(a,bad,c,5)[0]


class FakeMT5:
    COPY_TICKS_ALL = 0
    def __init__(self, now):
        self.now=now
        self.online=True
        self.closed=False
    def initialize(self, **kwargs): return True
    def terminal_info(self): return SimpleNamespace(connected=self.online, data_path="fake")
    def symbols_get(self): return [SimpleNamespace(name="XAUUSD.demo")]
    def symbol_select(self, symbol, visible): return True
    def symbol_info_tick(self, symbol): return SimpleNamespace(time_msc=int(self.now.timestamp()*1000), bid=4000., ask=4000.2)
    def copy_ticks_range(self, symbol, start, end, flags):
        times=pd.date_range(start,end,freq="min",inclusive="left")
        return np.array([(int(t.timestamp()*1000),4000.,4000.2) for t in times],dtype=[("time_msc","i8"),("bid","f8"),("ask","f8")])
    def last_error(self): return (0,"ok")
    def shutdown(self): self.closed=True


def test_read_only_poll_persistence_reconnect_and_stale(tmp_path):
    now=datetime(2026,11,16,12,5,tzinfo=timezone.utc)
    api=FakeMT5(now)
    feed=MT5Feed({"tick_cache_path":str(tmp_path/"ticks.db"),"warmup_days":0},api=api)
    first=feed.poll(now)
    assert first["status"] == "CONNECTED" and first["symbol"] == "XAUUSD.demo"
    assert len(first["bars1"]) == 5
    api.online=False
    assert feed.poll(now)["status"] == "DISCONNECTED"
    api.online=True
    assert feed.poll(now)["status"] == "CONNECTED"
    assert feed.poll(now+pd.Timedelta(seconds=40))["status"] == "STALE"
    feed.close()
    assert api.closed


def test_broker_wall_source_conversion_uses_dst_not_fixed_offset(tmp_path):
    feed=MT5Feed({"tick_cache_path":str(tmp_path/"ticks.db"),"mt5_timestamp_convention":"broker_wall"})
    winter=datetime(2026,1,5,10,tzinfo=timezone.utc)
    summer=datetime(2026,7,6,10,tzinfo=timezone.utc)
    assert feed._encode_stamp(winter).hour==12
    assert feed._encode_stamp(summer).hour==13
    assert feed._decode_stamp(feed._encode_stamp(winter))==winter
    assert feed._decode_stamp(feed._encode_stamp(summer))==summer
    feed.close()


def test_source_coverage_watermark_has_whole_seconds(tmp_path):
    now=datetime(2026,11,16,12,5,0,900000,tzinfo=timezone.utc)
    api=FakeMT5(now)
    feed=MT5Feed({"tick_cache_path":str(tmp_path/"ticks.db"),"warmup_days":0},api=api)
    state=feed.poll(now)
    assert datetime.fromisoformat(state["history_through_utc"]).microsecond==0
    feed.close()
