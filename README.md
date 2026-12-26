# XAUUSD 15-minute direction forecasts

**Five minutes into a gold candle, what is the probability it closes at or above its open?** This project estimates that probability after 1, 3, 5, 10 and 14 complete minutes. It compares a pooled LightGBM classifier with a Brownian motion baseline and includes a separate Polymarket paper-trading simulator.

The distinction between **elapsed time** and **forecast horizon** matters here. At minute 5 there are 10 minutes left. At minute 14 there is only one. Every forecast refers to the same candle and the same opening midpoint.

[Screenshots](#from-forecast-to-paper-trade) · [Run the demo](#run-the-demo) · [Research design](docs/methods.md) · [Aggregate results](results/) · [Paper trading](docs/paper-trading.md)

## From forecast to paper trade

### Gold Prediction

At 08:35 UTC, the simulated gold candle has 10 minutes left. LightGBM estimates a **77.0%** chance of closing at or above the open. The Brownian baseline estimates **59.3%**. The timeline below the chart shows which forecasts are already available.

![Standalone gold dashboard with midpoint candles, five forecast checkpoints and the two models’ Up and Down probabilities.](docs/screenshots/gold-prediction.png)

### Polymarket paper trading

Both models favor Up, but the price matters. With a simulated **60¢ ask**, the LightGBM account buys Up. The Brownian account skips the trade because its 59.3% estimate falls below the ask even before fees. The paper journal shows both decisions for the same five-minute checkpoint.

![Six simulated accounts for the 3, 5 and 10 minute checkpoints. The journal shows a LightGBM fill and a Brownian rejection.](docs/screenshots/polymarket-paper-trading.png)

Both screenshots use synthetic data. The [standalone demo](#open-the-local-dashboard) runs the gold dashboard. The paper trading panel is shown separately to illustrate the [simulator library](docs/paper-trading.md) and is not included in the demo UI.

## What did the model add?

The January–October 2026 fixed-origin evaluation used a single pre-2026 fit. At both primary checkpoints, LightGBM improved the **Brier score** by about 0.00056. Directional accuracy was essentially tied with the baseline. At minute 5, the baseline even classified a slightly larger share correctly.

| Elapsed | Time left | Candles | Current sign | Brownian accuracy | LightGBM accuracy | Brownian Brier | LightGBM Brier |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 min | 14 min | 19,493 | 59.09% | 58.84% | 59.09% | 0.23601 | 0.23557 |
| 3 min | 12 min | 19,708 | 66.34% | 65.97% | 66.18% | 0.21290 | 0.21206 |
| **5 min** | **10 min** | **19,708** | **70.74%** | **70.80%** | **70.74%** | **0.19026** | **0.18970** |
| **10 min** | **5 min** | **19,708** | **82.20%** | **82.17%** | **82.25%** | **0.12465** | **0.12409** |
| 14 min | 1 min | 19,708 | 92.31% | 92.31% | 92.31% | 0.05526 | 0.05526 |

“Current sign” simply predicts that the candle will finish on its current side of the open. Brier score measures the mean squared error of the predicted probabilities. Lower is better.

![Difference in Brier score for fixed-origin and quarterly fits, with 95% week-block intervals. Both intervals include zero at minute 14.](results/brier-gain.svg)

The chart compares the fixed fit with a model retrained each quarter. The gains vary by month. For example, the quarterly refit trailed the baseline at both primary checkpoints in September. See the [scores](results/final_2026_scores.csv), [uncertainty estimates](results/final_2026_uncertainty.csv) and [monthly breakdown](results/final_2026_monthly_stability.csv).

**These are historical broker-midpoint results.** Polymarket can settle on a different reference price. The evaluation excludes executable contract prices, fees, latency and fills. It cannot establish trading profitability.

## Run the demo

Use Python 3.12 in a fresh environment. From the repository root, run

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m pytest -q
```

The demo generates synthetic bid/ask bars, fits a small disposable model, reloads it, checks 250 checkpoint rows and replays one candle. It prints both probability estimates before revealing the outcome. No broker terminal, credentials or market connection are required. The temporary files are removed when the demo exits normally.

### Open the local dashboard

With Node.js and pnpm installed, build the React interface once.

```sh
cd frontend
pnpm install --frozen-lockfile
pnpm run build
cd ..
python demo.py --serve
```

Open [localhost on port 8000](http://127.0.0.1:8000/). Use **Advance one step** to move between checkpoints or **Play** to advance the replay. The dashboard labels simulated quotes separately from the historical research table. The [API documentation](http://127.0.0.1:8000/docs) also works without building the frontend.

## Explore the code

| Component | Start here |
| --- | --- |
| 32 point-in-time features and Brownian probability | [features.py](backend/xauusd/features.py) |
| Chronological training, calibration and holdout evaluation | [evaluate.py](research/evaluate.py) |
| Model loading and replay checks | [model.py](backend/xauusd/model.py) · [parity.py](backend/xauusd/parity.py) |
| Checkpoint scheduling, feed validation and outcome journal | [service.py](backend/xauusd/service.py) · [feed.py](backend/xauusd/feed.py) · [store.py](backend/xauusd/store.py) |
| FastAPI, WebSocket and React dashboard | [api.py](backend/xauusd/api.py) · [frontend](frontend/src/) |
| Polymarket contract checks, fills and local ledgers | [paper_sim](backend/paper_sim/) · [tests](tests/test_paper_core.py) |

## Reproducibility and scope

This public edition contains source code, tests, the [model specification](results/final_model_freeze.json) and aggregate research results. The original fitted trees, calibration coefficients, broker histories, per-candle predictions, private settings and trading journals remain private. The synthetic demo verifies the software path. Reproducing the reported scores requires the original historical inputs.

To evaluate the method on your own data, follow the [input format and evaluation guide](docs/methods.md#evaluate-your-own-data). The paper simulator is a separate library with synthetic order-book tests. It has no wallet, signing or order-submission interface.

Two vendored paper-fill modules retain their [upstream MIT license](backend/paper_sim/paper_vendor/LICENSE) and [provenance](backend/paper_sim/paper_vendor/PROVENANCE.md).
