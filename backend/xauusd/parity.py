"""Mandatory deterministic replay parity gate; never consumes golden features as inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn

from .features import build_features, load_bars
from .model import ModelBundle

FEATURE_RTOL = 1e-10
FEATURE_ATOL = 1e-9
PROBABILITY_ATOL = 1e-9


def verify_parity(bundle_dir: str | Path) -> dict:
    root = Path(bundle_dir)
    bundle = ModelBundle(root)
    replay15 = load_bars(root / "replay_15m_bidask.csv")
    replay1 = load_bars(root / "replay_1m_bidask.csv")
    rebuilt = build_features(replay15, replay1, bundle.features)
    golden = pd.read_csv(root / "golden_predictions.csv", parse_dates=["candle_time"])
    keys = ["candle_time", "elapsed_minutes"]
    if golden.duplicated(keys).any() or rebuilt.duplicated(keys).any():
        raise AssertionError("Duplicate golden/replay forecast keys")
    # Golden features are comparisons only, never inference inputs.
    actual = golden[keys].merge(rebuilt, on=keys, how="left", validate="one_to_one")
    if actual[bundle.features].isna().any().any() or len(actual) != len(golden):
        raise AssertionError("Replay did not reproduce every golden checkpoint")
    feature_errors = {}
    for name in bundle.features:
        observed, expected = actual[name].to_numpy(), golden[name].to_numpy()
        np.testing.assert_allclose(observed, expected, rtol=FEATURE_RTOL, atol=FEATURE_ATOL, err_msg=f"Feature parity failed: {name}")
        feature_errors[name] = float(np.max(np.abs(observed - expected)))
    np.testing.assert_array_equal(actual.y_up, golden.y_up, err_msg="Candle outcome parity failed")
    predicted = bundle.predict(actual)
    probability_errors = {}
    for name in ("p_ml_raw", "p_ml_cal", "p_base_raw", "p_base_cal"):
        observed, expected = predicted[name].to_numpy(), golden[name].to_numpy()
        np.testing.assert_allclose(observed, expected, rtol=0, atol=PROBABILITY_ATOL, err_msg=f"Probability parity failed: {name}")
        probability_errors[name] = float(np.max(np.abs(observed - expected)))
    return {
        "status": "PASS", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": bundle.manifest["version"], "rows": len(golden),
        "checkpoints": sorted(int(k) for k in golden.elapsed_minutes.unique()),
        "features": len(bundle.features), "feature_order": bundle.features,
        "first_candle_broker_time": str(golden.candle_time.min()),
        "last_candle_broker_time": str(golden.candle_time.max()),
        "replay_15m_rows": len(replay15), "replay_1m_rows": len(replay1),
        "feature_tolerance": {"rtol": FEATURE_RTOL, "atol": FEATURE_ATOL},
        "probability_tolerance": {"rtol": 0, "atol": PROBABILITY_ATOL},
        "feature_max_abs_error": feature_errors,
        "probability_max_abs_error": probability_errors,
        "verified_sha256": bundle.hashes,
        "runtime_versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "lightgbm": lightgbm.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
        "scope": "Historical replay implementation parity only. This does not establish historical-vendor versus MT5-broker feed or UTC/DST alignment, or live prediction accuracy.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify_parity(args.bundle)
    serialized = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
