from datetime import datetime, timedelta, timezone

import pytest

from xauusd.store import Store


def forecast(**changes):
    candle = datetime(2026, 10, 30, 8, 0, tzinfo=timezone.utc)
    data = {"mode": "replay", "candle_time": candle, "checkpoint": 5, "source_time": candle + timedelta(minutes=5),
            "bundle_digest": "abc", "model_version": "1.0.0", "p_up": .7, "p_brownian": .65,
            "p_raw": .72, "p_brownian_raw": .66, "open_mid": 4400., "snapshot": {"mid": 4401.}, "quality": "OK"}
    return {**data, **changes}


def test_forecasts_are_unique_and_immutable():
    store = Store(":memory:")
    assert store.save_forecast(forecast())
    assert not store.save_forecast(forecast(p_up=.1))
    assert store.history("replay")[0]["p_up"] == .7
    assert store.save_forecast(forecast(mode="live"))
    assert store.save_forecast(forecast(bundle_digest="changed"))


def test_labels_require_close_and_ties_are_up():
    store = Store(":memory:")
    item = forecast()
    store.save_forecast(item)
    candle = item["candle_time"]
    with pytest.raises(ValueError, match="before"):
        store.resolve("replay", candle, candle + timedelta(minutes=14), 4400., 4400.)
    store.resolve("replay", candle, candle + timedelta(minutes=15), 4400., 4400.)
    row = store.history("replay", asof=candle+timedelta(minutes=15))[0]
    assert row["actual"] == "Up" and row["correct"] is True
    with pytest.raises(ValueError, match="immutable"):
        store.resolve("replay", candle, candle+timedelta(minutes=16), 4400., 4399.)


def test_metrics_do_not_reveal_future_observations_after_replay_reset():
    store = Store(":memory:")
    item = forecast()
    store.save_forecast(item)
    candle = item["candle_time"]
    store.resolve("replay", candle, candle+timedelta(minutes=15), 4400., 4401.)
    before = store.metrics("replay", checkpoint=5, asof=candle+timedelta(minutes=10))[0]
    after = store.metrics("replay", checkpoint=5, asof=candle+timedelta(minutes=15))[0]
    assert before["n"] == 0 and before["accuracy"] is None
    assert after["n"] == 1 and after["accuracy"] == 1
    assert after["brier"] == pytest.approx(.09)


def test_forecast_boundary_and_late_live_guard():
    store = Store(":memory:")
    item = forecast()
    with pytest.raises(ValueError, match="boundary"):
        store.save_forecast(forecast(source_time=item["source_time"]+timedelta(seconds=1)))
    with pytest.raises(ValueError, match="Late"):
        store.save_forecast(forecast(mode="live", recorded_at=item["source_time"]+timedelta(seconds=11)))
    with pytest.raises(ValueError, match="Incomplete"):
        store.save_forecast(forecast(quality="DATA INCOMPLETE"))


def test_checkpoint_and_mode_scores_remain_separate():
    store = Store(":memory:")
    item = forecast()
    store.save_forecast(item)
    store.save_forecast(forecast(checkpoint=10, source_time=item["candle_time"]+timedelta(minutes=10), p_up=.2))
    store.resolve("replay", item["candle_time"], item["candle_time"]+timedelta(minutes=15), 4400, 4401)
    scores = store.metrics("replay")
    assert next(r for r in scores if r["checkpoint"] == 5)["accuracy"] == 1
    assert next(r for r in scores if r["checkpoint"] == 10)["accuracy"] == 0
    assert all(r["n"] == 0 for r in store.metrics("live"))


def test_date_only_end_filter_includes_the_selected_utc_day():
    store = Store(":memory:")
    store.save_forecast(forecast())
    assert len(store.history("replay", start="2026-10-30", end="2026-10-30")) == 1
    assert store.history("replay", end="2026-10-29") == []


def test_journal_rejects_broker_feed_identity_changes():
    store = Store(":memory:")
    store.bind_source("live", "broker-a-server")
    store.bind_source("live", "broker-a-server")
    store.bind_source("replay", "historical-vendor")
    with pytest.raises(ValueError, match="separate database"):
        store.bind_source("live", "broker-b-server")
