
import numpy as np
import pandas as pd
import pytest

from xauusd.features import CHECKPOINTS, DataIncomplete, LIVE_FEATURES, _minute_features, build_features, feature_row, load_bars
from xauusd.parity import verify_parity



@pytest.fixture(scope="module")
def histories(demo_bundle):
    return load_bars(demo_bundle / "replay_15m_bidask.csv"), load_bars(demo_bundle / "replay_1m_bidask.csv")


def test_demo_feature_and_probability_round_trip(demo_bundle):
    report = verify_parity(demo_bundle)
    assert report["status"] == "PASS"
    assert report["rows"] == 250
    assert report["features"] == 32
    assert report["checkpoints"] == list(CHECKPOINTS)


def test_future_observations_do_not_change_checkpoint(histories):
    bars15, bars1 = histories
    candle = pd.Timestamp("2026-10-30 10:30:00")
    expected = feature_row(bars15, bars1, candle, 5)
    changed15, changed1 = bars15.copy(), bars1.copy()
    # Change the current candle's unknown extrema/close and every future price.
    changed15.loc[candle:, :] *= 1.1
    changed15.loc[candle, ["bid_Open", "ask_Open"]] = bars15.loc[candle, ["bid_Open", "ask_Open"]]
    for side in ("bid", "ask"):
        changed15.loc[candle, f"{side}_Low"] = min(changed15.loc[candle, f"{side}_Low"], changed15.loc[candle, f"{side}_Open"])
    changed1.loc[candle + pd.Timedelta(minutes=5):, :] *= 1.3
    actual = feature_row(changed15, changed1, candle, 5)
    np.testing.assert_array_equal(expected[LIVE_FEATURES].to_numpy(), actual[LIVE_FEATURES].to_numpy())


def test_missing_checkpoint_bar_is_unavailable(histories):
    bars15, bars1 = histories
    candle = pd.Timestamp("2026-10-30 10:30:00")
    missing = bars1.drop(candle + pd.Timedelta(minutes=4))
    with pytest.raises(DataIncomplete, match="missing"):
        feature_row(bars15, missing, candle, 5)


def test_gap_jump_is_not_a_one_minute_return(histories):
    _, bars1 = histories
    first = bars1.iloc[:100].drop(bars1.index[60])
    features = _minute_features(first)
    assert np.isnan(features.loc[bars1.index[61], "ret1m"])
    assert np.isfinite(features.loc[bars1.index[62], "ret1m"])


def test_weekend_returns_reset(histories):
    _, bars1 = histories
    minute = _minute_features(bars1)
    gaps = minute.index.to_series().diff().dt.total_seconds().gt(3600)
    assert gaps.any()
    assert minute.loc[gaps, "ret1m"].isna().all()


def test_checkpoint_requires_warmup(histories):
    bars15, bars1 = histories
    rows = build_features(bars15.iloc[:300], bars1, LIVE_FEATURES)
    assert rows.empty


def test_reject_duplicate_and_utc_indexes(histories):
    bars15, bars1 = histories
    with pytest.raises(DataIncomplete, match="duplicate"):
        build_features(pd.concat([bars15.iloc[:2], bars15.iloc[1:3]]).sort_index(), bars1)
    utc = bars1.copy()
    utc.index = utc.index.tz_localize("UTC")
    with pytest.raises(DataIncomplete, match="naive"):
        build_features(bars15, utc)


def test_feature_order_cannot_be_silently_changed(histories):
    with pytest.raises(ValueError, match="order"):
        build_features(*histories, list(reversed(LIVE_FEATURES)))
