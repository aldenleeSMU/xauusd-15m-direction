# What the forecast measures

Let the midpoint be the average of the bid and ask. The binary outcome equals one when the midpoint close of the current 15-minute candle is greater than or equal to its opening midpoint. Exact ties count as Up.

For a candle opening at 10:00, the minute-5 forecast becomes available at 10:05. It can use the completed 10:04–10:05 bar and earlier information. It cannot use the close, high or low of the completed 10:00–10:15 candle. That candle's outcome becomes available at 10:15.

## Model inputs

The [feature builder](../backend/xauusd/features.py) shifts completed-candle inputs by one bar. Its 24 pre-candle features describe trailing returns, volatility, direction frequencies, prior candle shape and spread, elapsed gaps and calendar cycles. The other eight measure elapsed and remaining time, signed and absolute distance from the open, the last minute return, trailing minute volatility, closing spread and scaled distance.

For the baseline, let *d* be the log change from the opening midpoint in basis points, *σ* the trailing one-minute volatility in basis points and *k* the completed minutes. The raw Up probability is

```text
Φ(d / max(σ × √(15 − k), 0.05))
```

Here Φ is the standard normal cumulative distribution function. The volatility estimate uses up to 60 one-minute returns with at least 50 valid observations. Returns across gaps are excluded. LightGBM pools all five checkpoints. Each of the two models then receives its own logistic calibration for each checkpoint.

The live scheduler requires 385 earlier 15-minute bars and the complete minute sequence for the active candle. It withholds forecasts for missing or late data. The historical feature builder preserves the original research gap rules, so the eligible sample can vary by checkpoint. A [future-data mutation test](../tests/test_parity.py) checks the feature boundary.

## Historical evaluation

The evaluation window runs from January 1 through October 31, 2026 in the research clock. The fixed-origin model was fitted before January. The quarterly evaluation refitted before January, April, July and October, using only earlier data. The two modes score the same period and share observations.

Each training period ends before a 60-day validation window for early stopping, followed by a 60-day calibration window and the test segment. One-day buffers separate adjacent windows. A single classifier fits all eligible training rows. Checkpoint-specific Platt calibration uses the logit of each model's clipped probability. See the [frozen parameters](../results/final_model_freeze.json).

The [score table](../results/final_2026_scores.csv) reports accuracy at a 0.5 cutoff, balanced accuracy, Brier score, log loss and ROC AUC. The scoring helper clips probabilities to [0.0001, 0.9999]. Monthly scores and the bootstrap use the original calibrated probabilities, so subtracting the score-table Brier values can differ from the reported gain by less than 0.00000003.

The [uncertainty table](../results/final_2026_uncertainty.csv) uses 2,000 resamples of whole calendar weeks, preserving observations within each selected week. Positive gain means lower mean squared probability error for LightGBM. The 95% intervals are percentile intervals for each comparison. They do not adjust for multiple comparisons. At minute 14 both intervals include zero.

The [selected-signal report](../results/final_2026_selected_signals.csv) restricts minutes 5 and 10 to cases where LightGBM assigns its chosen side at least five percentage points more probability than the baseline assigns that same side. This is a subset of forecasts, independent of any contract price. In the fixed fit at minute 10, 1,276 of 19,708 candles passed the filter, with 73.98% directional accuracy. The result describes selection and coverage only.

## Evaluate your own data

Prepare two CSV files with separate, positive bid and ask prices. Each row starts at its bar's opening time. Timestamps must be unique and timezone-naive in the same research clock. The original research used an EET/EEST clock. Verify the mapping for your feed independently, especially around daylight-saving transitions.

**15-minute file**

```csv
broker_time,bid_Open,bid_High,bid_Low,bid_Close,ask_Open,ask_High,ask_Low,ask_Close
```

**1-minute file**

```csv
broker_time,bid_Open,bid_Close,ask_Open,ask_Close
```

Place the inputs under the ignored `data/` directory. Use a new output directory for each run.

```sh
python research/evaluate.py --bars15 data/m15.csv --bars1 data/m1.csv --output runtime/run-01
```

The script preserves the 2026 study dates. Supply history well before the holdout and through October 2026. Each fit needs more than 50,000 training checkpoint rows, more than 2,000 each for validation, calibration and evaluation, and more than 250 per checkpoint for calibration and evaluation. The command produces aggregate CSVs and a training audit. It does not export the fitted trees or per-candle predictions.

To rebuild the repository chart from the published aggregate uncertainty table, run `python research/plot_results.py`.

## Replay and live feeds

The demo generates independent simulated prices and small fitted artifacts in a temporary directory. Its numerical round trip tests serialization and feature reconstruction. The scores in the README come from the historical research run. The separately fitted deployment bundle was frozen at a later cutoff and remains private.

The optional read-only MetaTrader 5 adapter requires a compatible local installation, separately installed Python bindings, independently verified clock evidence and a compatible model bundle. The public demo rejects synthetic bundles in live mode. Only load trusted, locally generated joblib files. A manifest digest checks file consistency and cannot authenticate a third-party bundle.
