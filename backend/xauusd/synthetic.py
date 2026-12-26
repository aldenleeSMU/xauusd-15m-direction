"""Generate a disposable test bundle without accessing any broker or saved fit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .features import CHECKPOINTS, LIVE_FEATURES, PRE_FEATURES, build_features, load_bars
from .model import logit_input


def simulated_bars() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make internally consistent bid/ask bars with a weekend gap and variable spread."""
    rng = np.random.default_rng(42)
    times = pd.date_range("2026-10-12", "2026-10-30 22:59", freq="min", name="broker_time")
    times = times[times.weekday < 5]
    shocks = rng.normal(0, 0.00019, len(times))
    mid = 2400 * np.exp(np.cumsum(shocks))
    half_spread = rng.uniform(0.05, 0.14, len(times))
    minutes = pd.DataFrame(index=times)
    candles = {}
    for side, sign in (("bid", -1), ("ask", 1)):
        price = np.round(mid + sign * half_spread, 3)
        minutes[f"{side}_Open"] = np.r_[price[0], price[:-1]]
        minutes[f"{side}_Close"] = price
        endpoints = minutes[[f"{side}_Open", f"{side}_Close"]]
        by_candle = endpoints.groupby(times.floor("15min"))
        candles[f"{side}_Open"] = by_candle.first().iloc[:, 0]
        candles[f"{side}_High"] = by_candle.max().max(axis=1)
        candles[f"{side}_Low"] = by_candle.min().min(axis=1)
        candles[f"{side}_Close"] = by_candle.last().iloc[:, 1]
    return pd.DataFrame(candles), minutes


def make_demo_bundle(path: Path) -> Path:
    """Fit a tiny model locally and export 50 later candles for replay checks."""
    path.mkdir(parents=True, exist_ok=False)
    bars, minutes = simulated_bars()
    bars.to_csv(path / "replay_15m_bidask.csv", index_label="broker_time")
    minutes.to_csv(path / "replay_1m_bidask.csv", index_label="broker_time")
    frame = build_features(load_bars(path / "replay_15m_bidask.csv"),
                           load_bars(path / "replay_1m_bidask.csv"))
    start = pd.Timestamp("2026-10-30 10:30")
    calibration_start = start - pd.Timedelta(days=2)
    train = frame[frame.candle_time < calibration_start]
    cal = frame[(frame.candle_time >= calibration_start) & (frame.candle_time < start)]
    fixture = frame[frame.candle_time >= start].copy()
    model = lgb.LGBMClassifier(n_estimators=24, num_leaves=7, random_state=42,
                               min_child_samples=60, n_jobs=1, verbosity=-1)
    model.fit(train[LIVE_FEATURES], train.y_up)
    model.booster_.save_model(str(path / "lightgbm_model.txt"))
    raw = model.predict_proba(cal[LIVE_FEATURES])[:, 1]
    fixture["p_ml_raw"] = model.predict_proba(fixture[LIVE_FEATURES])[:, 1]
    fixture["p_base_raw"] = fixture.p_brownian.clip(1e-4, 1 - 1e-4)
    calibrators = {}
    for name, prefix, probabilities in (("lightgbm", "ml", raw),
                                         ("brownian", "base", cal.p_brownian.to_numpy())):
        calibrators[name] = {}
        for k in CHECKPOINTS:
            fit_rows = cal.elapsed_minutes.eq(k)
            use_rows = fixture.elapsed_minutes.eq(k)
            curve = LogisticRegression(C=2.0, max_iter=300)
            curve.fit(logit_input(probabilities[fit_rows]), cal.loc[fit_rows, "y_up"])
            calibrators[name][k] = curve
            x = logit_input(fixture.loc[use_rows, f"p_{prefix}_raw"])
            fixture.loc[use_rows, f"p_{prefix}_cal"] = curve.predict_proba(x)[:, 1]
    joblib.dump(calibrators, path / "checkpoint_calibrators.joblib", compress=3)
    fixture.to_csv(path / "golden_predictions.csv", index=False)
    schema = {"live_features": LIVE_FEATURES, "pre_features": PRE_FEATURES}
    (path / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    manifest = {
        "model_name": "Synthetic replay", "version": "demo", "synthetic": True,
        "feature_order": LIVE_FEATURES, "checkpoints": CHECKPOINTS,
        "best_iteration": model.booster_.num_trees(),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()},
    }
    (path / "model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path
