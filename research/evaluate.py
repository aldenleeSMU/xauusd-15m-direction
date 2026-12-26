"""Run the final XAUUSD validation protocol on user-supplied, local bid/ask bars."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from xauusd.features import CHECKPOINTS, LIVE_FEATURES, build_features, load_bars

SPEC = json.loads((ROOT / "results/final_model_freeze.json").read_text(encoding="utf-8"))
FINAL_START = pd.Timestamp(SPEC["holdout_start"])
FINAL_END = pd.Timestamp(SPEC["holdout_end_exclusive"])
ALL_CHECKPOINTS = list(CHECKPOINTS)
PRIMARY_CHECKPOINTS = SPEC["primary_checkpoints"]
DISAGREEMENT_THRESHOLD = SPEC["disagreement_threshold"]


def make_lgb():
    return lgb.LGBMClassifier(**SPEC["model_parameters"])


def assess(label,y,p):
    y=np.asarray(y,dtype=int)
    p=np.clip(np.asarray(p,dtype=float),1e-4,1-1e-4)
    return dict(model=label,n=len(y),accuracy=accuracy_score(y,p>=.5),
                balanced_accuracy=balanced_accuracy_score(y,p>=.5),
                brier=brier_score_loss(y,p),logloss=log_loss(y,p,labels=[0,1]),
                auc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan)


def platt_predict(p_cal, y_cal, p_test):
    """Fit sigmoid calibration on past data only."""
    def logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-4, 1-1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)

    clf = LogisticRegression(
        C=2.0, solver="lbfgs", max_iter=300
    )
    clf.fit(logit(p_cal), np.asarray(y_cal, dtype=int))
    return clf.predict_proba(logit(p_test))[:, 1]


def weekly_brier_bootstrap(timestamps, y, p_baseline, p_ml, reps=1500, seed=20261116):
    d=pd.DataFrame({
        'week':pd.DatetimeIndex(pd.to_datetime(timestamps)).to_period('W').astype(str),
        'y':np.asarray(y,dtype=float),
        'p_base':np.asarray(p_baseline,dtype=float),
        'p_ml':np.asarray(p_ml,dtype=float),
    })
    d['improvement']=(d.p_base-d.y)**2-(d.p_ml-d.y)**2
    g=d.groupby('week').improvement.agg(['sum','size'])
    rng=np.random.default_rng(seed)
    draw=rng.integers(0,len(g),size=(reps,len(g)))
    sums=g['sum'].to_numpy();counts=g['size'].to_numpy()
    boot=sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
    ci=np.quantile(boot,[.025,.975])
    return float(d.improvement.mean()),float(ci[0]),float(ci[1]),len(g)


def week_block_ci(d, reps=2000, seed=42):
    x = d.copy()
    x["week"] = (
        x["candle_time"].dt.to_period("W").astype(str)
    )

    weekly = x.groupby("week").agg(
        n=("hit", "size"),
        hit_sum=("hit", "sum"),
        ml_sum=("ml_conf", "sum"),
        gain_sum=("brier_gain", "sum")
    )

    a = weekly.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)

    draws = rng.integers(
        0, len(a), size=(reps, len(a))
    )

    sampled = a[draws].sum(axis=1)

    hit_rate = sampled[:, 1] / sampled[:, 0]
    ml_conf = sampled[:, 2] / sampled[:, 0]
    brier_gain = sampled[:, 3] / sampled[:, 0]

    return {
        "hit_ci_low": np.quantile(hit_rate, 0.025),
        "hit_ci_high": np.quantile(hit_rate, 0.975),
        "calibration_gap_ci_low": np.quantile(
            hit_rate - ml_conf, 0.025
        ),
        "calibration_gap_ci_high": np.quantile(
            hit_rate - ml_conf, 0.975
        ),
        "brier_ci_low": np.quantile(brier_gain, 0.025),
        "brier_ci_high": np.quantile(brier_gain, 0.975)
    }


def fit_and_forecast(live, start, end, mode):
    """
    All fitting, early stopping, and calibration occur
    strictly before the first prediction in this segment.
    """

    clock = live["candle_time"]

    cal_end = start - pd.Timedelta(days=1)
    cal_start = cal_end - pd.Timedelta(days=60)

    val_end = cal_start - pd.Timedelta(days=1)
    val_start = val_end - pd.Timedelta(days=60)

    train_end = val_start - pd.Timedelta(days=1)

    train = live.loc[clock < train_end].copy()

    valid = live.loc[
        (clock >= val_start) & (clock < val_end)
    ].copy()

    calib = live.loc[
        (clock >= cal_start) & (clock < cal_end)
    ].copy()

    test = live.loc[
        (clock >= start) & (clock < end)
    ].copy()

    if len(train) <= 50000 or min(len(valid), len(calib), len(test)) <= 2000:
        raise ValueError(f"Insufficient history for the segment starting {start.date()}")

    assert (
        train.candle_time.max()
        < valid.candle_time.min()
        < calib.candle_time.min()
        < test.candle_time.min()
    )

    model = make_lgb()

    model.fit(
        train[LIVE_FEATURES],
        train["y_up"],
        eval_set=[
            (valid[LIVE_FEATURES], valid["y_up"])
        ],
        eval_metric="binary_logloss",
        callbacks=[
            lgb.early_stopping(60, verbose=False)
        ]
    )

    p_cal = model.predict_proba(
        calib[LIVE_FEATURES]
    )[:, 1]

    p_test = model.predict_proba(
        test[LIVE_FEATURES]
    )[:, 1]

    out = test[[
        "candle_time",
        "elapsed_minutes",
        "y_up",
        "distance_from_open_bp",
        "p_brownian"
    ]].reset_index(drop=True).copy()

    out["p_ml_raw"] = p_test
    out["p_base_raw"] = np.clip(
        out["p_brownian"].to_numpy(), 1e-4, 1-1e-4
    )

    out["p_ml_cal"] = np.nan
    out["p_base_cal"] = np.nan

    for k in ALL_CHECKPOINTS:
        c_mask = (
            calib["elapsed_minutes"].eq(k).to_numpy()
        )

        t_mask = (
            out["elapsed_minutes"].eq(k).to_numpy()
        )

        if min(c_mask.sum(), t_mask.sum()) <= 250:
            raise ValueError(f"Too few examples at minute {k} for {start.date()}")

        out.loc[t_mask, "p_ml_cal"] = platt_predict(
            p_cal[c_mask],
            calib["y_up"].to_numpy()[c_mask],
            out.loc[t_mask, "p_ml_raw"].to_numpy()
        )

        out.loc[t_mask, "p_base_cal"] = platt_predict(
            calib["p_brownian"].to_numpy()[c_mask],
            calib["y_up"].to_numpy()[c_mask],
            out.loc[t_mask, "p_base_raw"].to_numpy()
        )

    assert out[
        ["p_ml_cal", "p_base_cal"]
    ].notna().all().all()

    out["evaluation_mode"] = mode
    out["forecast_period"] = (
        f"{start.date()}_{end.date()}"
    )

    info = {
        "mode": mode,
        "forecast_start": str(start),
        "forecast_end": str(end),
        "train_rows": len(train),
        "validation_rows": len(valid),
        "calibration_rows": len(calib),
        "test_rows": len(test),
        "best_iteration": model.best_iteration_
    }

    del model, train, valid, calib, test
    gc.collect()

    return out, info


def write_reports(final_predictions, output):
    score_rows = []
    uncertainty_rows = []
    selected_rows = []
    monthly_rows = []

    for mode, dataset in final_predictions.groupby(
        "evaluation_mode"
    ):

        print("\nEVALUATION MODE:", mode.upper())

        for k, d in dataset.groupby("elapsed_minutes"):

            for model_name, col in [
                ("Brownian calibrated", "p_base_cal"),
                ("LightGBM calibrated", "p_ml_cal")
            ]:
                result = assess(
                    model_name,
                    d["y_up"],
                    d[col]
                )

                result["evaluation_mode"] = mode
                result["checkpoint"] = int(k)

                score_rows.append(result)

            # Naive direction benchmark.
            current_sign = (
                d["distance_from_open_bp"] >= 0
            ).astype(int)

            sign_accuracy = (
                current_sign == d["y_up"]
            ).mean()

            gain, lo, hi, weeks = weekly_brier_bootstrap(
                d["candle_time"],
                d["y_up"],
                d["p_base_cal"],
                d["p_ml_cal"],
                reps=2000,
                seed=2026 + int(k)
            )

            uncertainty_rows.append({
                "mode": mode,
                "checkpoint": int(k),
                "current_sign_accuracy": sign_accuracy,
                "brier_gain": gain,
                "ci_low": lo,
                "ci_high": hi,
                "weeks": weeks
            })

        # Candidate signal evaluation.
        for k in PRIMARY_CHECKPOINTS:

            d = dataset.loc[
                dataset["elapsed_minutes"] == k
            ].copy()

            d["side_up"] = d["p_ml_cal"] >= 0.5

            d["ml_conf"] = np.where(
                d["side_up"],
                d["p_ml_cal"],
                1 - d["p_ml_cal"]
            )

            d["base_conf"] = np.where(
                d["side_up"],
                d["p_base_cal"],
                1 - d["p_base_cal"]
            )

            d["hit"] = (
                d["side_up"].astype(int) == d["y_up"]
            ).astype(int)

            d["brier_gain"] = (
                (d["p_base_cal"] - d["y_up"])**2
                - (d["p_ml_cal"] - d["y_up"])**2
            )

            selected = d.loc[
                (d["ml_conf"] - d["base_conf"])
                >= DISAGREEMENT_THRESHOLD
            ].copy()

            if len(selected) > 30:

                # Resample calendar weeks as whole blocks.
                selected_ci = week_block_ci(
                    selected, reps=2000,
                    seed=2026 + int(k)
                )

                selected_rows.append({
                    "mode": mode,
                    "checkpoint": k,
                    "signals": len(selected),
                    "coverage": len(selected) / len(d),
                    "hit_rate": selected["hit"].mean(),
                    "ml_confidence":
                        selected["ml_conf"].mean(),
                    "baseline_confidence":
                        selected["base_conf"].mean(),
                    "brier_gain":
                        selected["brier_gain"].mean(),
                    **selected_ci
                })

        # Monthly stability.
        x = dataset.copy()
        x["month"] = (
            x["candle_time"].dt.to_period("M").astype(str)
        )

        for (month, k), d in x.groupby(
            ["month", "elapsed_minutes"]
        ):

            if k not in PRIMARY_CHECKPOINTS:
                continue

            y = d["y_up"].to_numpy()
            p_ml = d["p_ml_cal"].to_numpy()
            p_base = d["p_base_cal"].to_numpy()

            monthly_rows.append({
                "mode": mode,
                "month": month,
                "checkpoint": int(k),
                "n": len(d),
                "accuracy":
                    np.mean((p_ml >= 0.5) == y),
                "brier_ml":
                    np.mean((p_ml - y)**2),
                "brier_baseline":
                    np.mean((p_base - y)**2),
                "brier_gain":
                    np.mean((p_base - y)**2)
                    - np.mean((p_ml - y)**2)
            })


    final_scores = pd.DataFrame(score_rows)
    final_uncertainty = pd.DataFrame(uncertainty_rows)
    final_selected = pd.DataFrame(selected_rows)
    final_monthly = pd.DataFrame(monthly_rows)

    outputs = {
        "final_2026_scores.csv": final_scores,
        "final_2026_uncertainty.csv": final_uncertainty,
        "final_2026_selected_signals.csv": final_selected,
        "final_2026_monthly_stability.csv": final_monthly
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            output / filename, index=False
        )


def run(bars15, bars1, output):
    if SPEC["features"] != LIVE_FEATURES or SPEC["checkpoints"] != ALL_CHECKPOINTS:
        raise ValueError("The research specification and the feature code disagree")
    live = build_features(load_bars(bars15), load_bars(bars1))
    fixed, info = fit_and_forecast(live, FINAL_START, FINAL_END, "fixed_origin")
    audit = [info]
    parts = [fixed]
    for start in pd.date_range(FINAL_START, FINAL_END, freq="QS", inclusive="left"):
        end = min(start + pd.DateOffset(months=3), FINAL_END)
        pred, info = fit_and_forecast(live, start, end, "quarterly_walkforward")
        parts.append(pred)
        audit.append(info)
    combined = pd.concat(parts, ignore_index=True)
    keys = ["evaluation_mode", "candle_time", "elapsed_minutes"]
    if combined.duplicated(keys).any():
        raise ValueError("Duplicate forecasts within an evaluation mode")
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(audit).to_csv(output / "training_audit.csv", index=False)
    write_reports(combined, output)
    print(f"Aggregate reports written to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars15", type=Path, required=True)
    parser.add_argument("--bars1", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runtime/evaluation")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory to preserve previous runs.")
    run(args.bars15, args.bars1, args.output)
