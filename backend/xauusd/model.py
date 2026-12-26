"""Verified local frozen-model loading and checkpoint-specific calibration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CHECKPOINTS, LIVE_FEATURES, PRE_FEATURES


def verify_artifacts(bundle_dir: str | Path, manifest: dict | None = None) -> dict[str, str]:
    root = Path(bundle_dir)
    manifest = manifest or json.loads((root / "model_manifest.json").read_text(encoding="utf-8"))
    expected = manifest.get("sha256", {})
    required = {"lightgbm_model.txt", "checkpoint_calibrators.joblib", "feature_schema.json", "golden_predictions.csv", "replay_15m_bidask.csv", "replay_1m_bidask.csv"}
    if not required.issubset(expected):
        raise ValueError("Manifest lacks required artifact hashes")
    verified = {}
    for name, digest in expected.items():
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Manifest contains an unsafe artifact path")
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"Artifact SHA256 mismatch: {name}")
        verified[name] = actual
    return verified


def logit_input(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


class ModelBundle:
    def __init__(self, bundle_dir: str | Path):
        self.root = Path(bundle_dir)
        self.manifest = json.loads((self.root / "model_manifest.json").read_text(encoding="utf-8"))
        self.hashes = verify_artifacts(self.root, self.manifest)
        self.features = self.manifest["feature_order"]
        schema = json.loads((self.root / "feature_schema.json").read_text(encoding="utf-8"))
        if self.features != LIVE_FEATURES or schema["live_features"] != self.features or schema["pre_features"] != PRE_FEATURES:
            raise ValueError("Frozen feature schema/order mismatch")
        if self.manifest["checkpoints"] != list(CHECKPOINTS):
            raise ValueError("Unexpected checkpoint specification")
        self.booster = lgb.Booster(model_file=str(self.root / "lightgbm_model.txt"))
        if self.booster.feature_name() != self.features:
            raise ValueError("LightGBM feature names/order do not match manifest")
        if self.booster.num_trees() != self.manifest["best_iteration"]:
            raise ValueError("LightGBM tree count differs from frozen model")
        # Only load trusted local files. A matching hash alone cannot establish trust.
        self.calibrators = joblib.load(self.root / "checkpoint_calibrators.joblib")
        for name in ("lightgbm", "brownian"):
            if set(self.calibrators[name]) != set(CHECKPOINTS):
                raise ValueError(f"Missing {name} checkpoint calibrator")
            for calibrator in self.calibrators[name].values():
                if list(calibrator.classes_) != [0, 1] or calibrator.n_features_in_ != 1:
                    raise ValueError("Invalid binary probability calibrator")

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        values = frame[self.features].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Inference requires finite, complete features")
        if not frame.elapsed_minutes.isin(CHECKPOINTS).all():
            raise ValueError("Inference requested outside approved checkpoints")
        result = frame.copy()
        result["p_ml_raw"] = self.booster.predict(frame[self.features], num_threads=1)
        result["p_base_raw"] = np.clip(result.p_brownian, 1e-4, 1 - 1e-4)
        result["p_ml_cal"], result["p_base_cal"] = np.nan, np.nan
        for k in CHECKPOINTS:
            mask = result.elapsed_minutes.eq(k)
            if not mask.any():
                continue
            for name, source, target in (
                ("lightgbm", "p_ml_raw", "p_ml_cal"),
                ("brownian", "p_base_raw", "p_base_cal"),
            ):
                result.loc[mask, target] = self.calibrators[name][k].predict_proba(logit_input(result.loc[mask, source].to_numpy()))[:, 1]
        if not np.isfinite(result[["p_ml_raw", "p_ml_cal", "p_base_raw", "p_base_cal"]].to_numpy()).all():
            raise ValueError("Non-finite model probability")
        return result
