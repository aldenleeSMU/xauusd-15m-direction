from datetime import datetime, timedelta, timezone
from pathlib import Path
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from xauusd.config import APP_ROOT, RUNTIME_ROOT, Settings
from xauusd.service import Engine


@pytest.fixture
def engine(tmp_path, demo_bundle):
    service = Engine(Settings(bundle_dir=demo_bundle, database=tmp_path / "journal.sqlite3"))
    service.initialize()
    yield service
    service.close()


def test_replay_uses_real_model_and_hides_unobserved_outcomes(engine):
    snapshot = engine.snapshot()
    assert snapshot["parity"]["status"] == "PASS"
    assert snapshot["mode"] == "replay"
    assert [row["checkpoint"] for row in snapshot["history"]] == [5, 3, 1]
    reference = pd.read_csv(engine.settings.bundle_dir / "golden_predictions.csv").iloc[2]
    assert snapshot["latest"]["p_up"] == pytest.approx(reference.p_ml_cal, abs=1e-9)
    assert snapshot["latest"]["p_brownian"] == pytest.approx(reference.p_base_cal, abs=1e-9)
    assert all(row["actual"] is None for row in snapshot["history"])
    assert all(row["n"] == 0 for row in snapshot["metrics"])
    assert max(pd.Timestamp(x["time"]) for x in snapshot["chart"]) <= pd.Timestamp(snapshot["asof"])


def test_checkpoint_scheduler_records_once_and_resolves_only_after_close(engine):
    initial = engine.now
    engine.advance(initial + timedelta(minutes=9))
    snapshot = engine.snapshot()
    assert len(snapshot["history"]) == 5
    assert all(row["actual"] is None for row in snapshot["history"])
    engine.advance(initial + timedelta(minutes=10))
    snapshot = engine.snapshot()
    assert len(snapshot["history"]) == 5
    assert all(row["actual"] == "Down" for row in snapshot["history"])
    assert all(row["n"] == 1 for row in snapshot["metrics"])
    engine.advance(engine.now)
    assert len(engine.snapshot()["history"]) == 5
    engine.replay_control("reset")
    assert engine.snapshot()["history"] == []
    assert all(row["n"] == 0 for row in engine.snapshot()["metrics"])


def test_current_future_ohlc_is_not_read_by_replay(engine):
    initial = engine.now
    baseline = engine.snapshot()["latest"]["p_up"]
    start = pd.Timestamp(engine.clock.to_broker(initial)).floor("15min")
    for side in ("bid", "ask"):
        engine._source15.loc[start, f"{side}_High"] *= 4
        engine._source15.loc[start, f"{side}_Low"] /= 4
        engine._source15.loc[start, f"{side}_Close"] *= 2
    bars15, bars1 = engine._observed(initial)
    selected = engine._features_at(bars15, bars1, start, 5)
    assert engine.model.predict(selected).iloc[0].p_ml_cal == baseline
    assert bars15.loc[start, "bid_High"] < 10000


def test_live_outcome_requires_consistent_minute_and_candle_prices(engine):
    item=engine.snapshot()["latest"].copy()
    item["mode"]="live"
    item["recorded_at"]=item["source_time"]
    engine.store.save_forecast(item)
    close=datetime.fromisoformat(item["candle_time"])+timedelta(minutes=15)
    bars15,bars1=engine._observed(close)
    start=pd.Timestamp(engine.clock.to_broker(datetime.fromisoformat(item["candle_time"])))
    bad=bars1.copy()
    bad.loc[start+pd.Timedelta(minutes=14),"ask_Close"]+=1
    engine.mode="live"
    engine._resolve_available(bars15,bad,close)
    assert engine.store.history("live",asof=close)[0]["actual"] is None
    engine._resolve_available(bars15,bars1,close)
    assert engine.store.history("live",asof=close)[0]["actual"]=="Down"


@pytest.fixture
def closing_session_candle(tmp_path):
    from xauusd.feed import BrokerClock, SourceClock
    schedule = {"weekdays": [0, 1, 2, 3, 4], "open": "01:05", "close": "23:55"}
    service = Engine(Settings(mode="live", database=tmp_path/"session_outcomes.db", raw={"market_session": schedule}))
    service.clock = BrokerClock("Europe/Helsinki")
    service.feed = SimpleNamespace(source_clock=SourceClock("new_york_close"), close=lambda: None)
    service.bundle_digest = "frozen-test-bundle"
    # During the US/EU autumn mismatch, source23:45 is model-feature22:45.
    start = pd.Timestamp("2026-10-27 22:45:00")
    utc = service.clock.to_utc(start.to_pydatetime())
    minutes = pd.DataFrame({"bid_Open": [4000+i*.01 for i in range(10)],
                            "bid_Close": [4000.005+i*.01 for i in range(10)],
                            "ask_Open": [4000.2+i*.01 for i in range(10)],
                            "ask_Close": [4000.205+i*.01 for i in range(10)]},
                           index=pd.date_range(start, periods=10, freq="min"))
    candle = {}
    for side in ("bid", "ask"):
        candle[f"{side}_Open"] = minutes.iloc[0][f"{side}_Open"]
        candle[f"{side}_Close"] = minutes.iloc[-1][f"{side}_Close"]
        candle[f"{side}_High"] = minutes[f"{side}_Close"].max()
        candle[f"{side}_Low"] = minutes[f"{side}_Open"].min()
    bars = pd.DataFrame([candle], index=pd.DatetimeIndex([start]))
    service.store.save_forecast({"mode":"live", "candle_time":utc, "checkpoint":10,
        "source_time":utc+timedelta(minutes=10), "recorded_at":utc+timedelta(minutes=10),
        "bundle_digest":service.bundle_digest, "model_version":"1.0.0", "p_up":.6,
        "p_brownian":.55, "p_raw":.61, "p_brownian_raw":.56, "open_mid":4000.1,
        "snapshot":{}, "quality":"OK"})
    yield service, bars, minutes, utc+timedelta(minutes=15)
    service.close()


def test_session_closing_partial_candle_resolves_only_at_fifteen_minute_boundary(closing_session_candle):
    service, bars, minutes, close = closing_session_candle
    service._resolve_available(bars, minutes, close-timedelta(microseconds=1))
    assert service.store.history("live", asof=close)[0]["actual"] is None
    service._resolve_available(bars, minutes, close)
    outcome = service.store.history("live", asof=close)[0]
    assert outcome["actual"] == "Up"
    assert outcome["outcome_observed_at"] == close.isoformat()
    assert service.store.metrics("live", checkpoint=10, asof=close)[0]["n"] == 1
    assert len(minutes) == 10  # No synthetic observations were inserted for the closed five minutes.


@pytest.mark.parametrize("fault", ["missing_expected", "outside_session", "inconsistent_close"])
def test_session_closing_outcome_withheld_for_unexpected_data_fault(closing_session_candle, fault):
    service, bars, minutes, close = closing_session_candle
    bad = minutes.copy()
    if fault == "missing_expected":
        bad = bad.drop(bad.index[5])
    elif fault == "outside_session":
        extra = bad.iloc[-1:].copy()
        extra.index = pd.DatetimeIndex([bad.index[-1]+pd.Timedelta(minutes=1)])
        bad = pd.concat([bad, extra])
    else:
        bad.loc[bad.index[-1], "ask_Close"] += 1
    service._resolve_available(bars, bad, close)
    assert service.store.history("live", asof=close)[0]["actual"] is None
    assert service.store.metrics("live", checkpoint=10, asof=close)[0]["n"] == 0


def test_missing_current_minute_withholds_forecast(engine):
    start = pd.Timestamp(engine.clock.to_broker(engine.now)).floor("15min")
    bars15, bars1 = engine._observed(engine.now)
    bars1 = bars1.drop(start + pd.Timedelta(minutes=1))
    with pytest.raises(ValueError, match="Missing complete minute"):
        engine._features_at(bars15, bars1, start, 5)


def test_config_keeps_live_gated_and_resolves_cache_path(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"mode":"live","tick_cache_path":"runtime/ticks.db"}')
    settings = Settings.load(config)
    assert not settings.timezone_verified
    assert Path(settings.raw["tick_cache_path"]) == tmp_path / "runtime" / "ticks.db"
    assert settings.database == RUNTIME_ROOT / "forecasts.sqlite3"


def test_slow_poll_cannot_backdate_a_live_checkpoint(tmp_path, monkeypatch):
    from xauusd.feed import BrokerClock
    import xauusd.service as service_module
    wall = datetime(2026, 11, 16, 8, 5, tzinfo=timezone.utc)
    clock = BrokerClock()
    clock.verified = True
    feed = SimpleNamespace(clock=clock, poll=lambda _: {"status": "CONNECTED", "reason": "ok"}, close=lambda: None)
    engine = Engine(Settings(mode="live", database=tmp_path/"late.db", timezone_verified=True), feed=feed)
    engine.clock = clock
    invoked = []
    engine.forecast = lambda *args: invoked.append(args)
    counter = iter([100., 112.])
    monkeypatch.setattr(service_module.time, "perf_counter", lambda: next(counter))
    asyncio.run(engine.tick(wall))
    assert engine.now == wall + timedelta(seconds=12)
    assert not invoked
    assert engine.status == "DATA INCOMPLETE"
    engine.close()


def test_snapshot_survives_ambiguous_broker_hour(engine):
    engine.now = datetime(2026, 10, 25, 1, 5, tzinfo=timezone.utc)
    state = engine.snapshot()
    assert state["status"] == "FORECAST UNAVAILABLE"
    assert state["candle"] is None
    assert state["latest"] is None


def test_poll_crossing_boundary_waits_for_tick_history_watermark(engine, monkeypatch):
    import xauusd.service as service_module
    at = engine.now
    bars15, bars1 = engine._observed(at)
    wall = at - timedelta(milliseconds=200)
    engine.mode = "live"
    engine.settings = replace(engine.settings, mode="live", timezone_verified=True)
    engine.clock.verified = True
    engine.feed = SimpleNamespace(close=lambda: None, poll=lambda _: {
        "status": "CONNECTED", "reason": "ok", "bars15": bars15, "bars1": bars1,
        "history_through_utc": wall.isoformat()})
    calls = []
    monkeypatch.setattr(engine, "forecast", lambda *args: calls.append(args))
    counter = iter([100., 100.4])
    monkeypatch.setattr(service_module.time, "perf_counter", lambda: next(counter, 100.4))
    asyncio.run(engine.tick(wall))
    assert not calls
    assert engine.status == "DATA INCOMPLETE"
    assert "not yet complete" in engine.reason
    broker_boundary = pd.Timestamp(engine.clock.to_broker(at))
    assert broker_boundary-pd.Timedelta(minutes=1) not in engine.bars1.index
    assert engine.history() == []


def test_http_and_websocket_deliver_timestamped_forecasts(tmp_path, demo_bundle):
    from fastapi.testclient import TestClient
    from xauusd.api import create_app
    settings = Settings(bundle_dir=demo_bundle, database=tmp_path/"http.sqlite3")
    with TestClient(create_app(settings)) as client:
        schema = client.get("/openapi.json").json()
        assert schema["paths"]["/api/state"]["get"]["responses"]["200"]["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/Snapshot"}
        forecast_properties = schema["components"]["schemas"]["Forecast"]["properties"]
        assert forecast_properties["checkpoint"]["enum"] == [1, 3, 5, 10, 14]
        assert forecast_properties["p_up"]["minimum"] == 0
        state = client.get("/api/state").json()
        assert state["latest"]["checkpoint"] == 5
        assert 0 < state["latest"]["p_up"] < 1
        assert client.get("/api/metrics?checkpoint=5").json()[0]["n"] == 0
        with client.websocket_connect("/ws") as websocket:
            pushed = websocket.receive_json()
            assert pushed["latest"]["source_time"] == state["latest"]["source_time"]
        for _ in range(3):
            assert client.post("/api/replay", json={"action": "step"}).status_code == 200
        assert client.get("/api/metrics?checkpoint=5").json()[0]["n"] == 1
        assert client.get("/api/metrics?checkpoint=7").status_code == 422
        assert client.post("/api/replay", json={"action":"reset"}).status_code == 200
        assert client.get("/api/history").json() == []
