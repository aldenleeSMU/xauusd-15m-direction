"""Cross-check the published aggregates without the private price histories."""
import json
from pathlib import Path

import pandas as pd
import pytest

from xauusd.features import CHECKPOINTS, LIVE_FEATURES
from xauusd.config import Settings
from xauusd.service import Engine

RESULTS = Path(__file__).resolve().parents[1] / "results"


def report(name):
    return pd.read_csv(RESULTS / f"final_2026_{name}.csv")


def test_spec_matches_inference():
    spec = json.loads((RESULTS / "final_model_freeze.json").read_text(encoding="utf-8"))
    assert spec["features"] == LIVE_FEATURES
    assert spec["checkpoints"] == list(CHECKPOINTS)


@pytest.mark.parametrize("mode", ["fixed_origin", "quarterly_walkforward"])
def test_counts_and_brier_gains(mode):
    scores = report("scores").query("evaluation_mode == @mode")
    intervals = report("uncertainty").query("mode == @mode").set_index("checkpoint")
    monthly = report("monthly_stability").query("mode == @mode")
    selected = report("selected_signals").query("mode == @mode").set_index("checkpoint")
    assert len(scores) == 10
    for k in CHECKPOINTS:
        pair = scores.query("checkpoint == @k").set_index("model")
        ml, base = pair.loc["LightGBM calibrated"], pair.loc["Brownian calibrated"]
        assert ml.n == base.n
        # assess() clips to [0.0001, 0.9999]. The bootstrap uses the original
        # calibrated probabilities. Their reported differences agree to 6 decimals.
        delta = intervals.loc[k, "brier_gain"]
        assert base.brier - ml.brier == pytest.approx(delta, abs=5e-8)
        if k in (5, 10):
            m = monthly.query("checkpoint == @k")
            assert m.n.sum() == ml.n
            assert (m.brier_gain * m.n).sum() / ml.n == pytest.approx(delta, abs=1e-12)
            assert (m.brier_ml * m.n).sum() / ml.n == pytest.approx(ml.brier, abs=1e-12)
            assert (m.accuracy * m.n).sum() / ml.n == pytest.approx(ml.accuracy, abs=1e-12)
            assert selected.loc[k, "signals"] / ml.n == pytest.approx(selected.loc[k, "coverage"])


def test_demo_cannot_run_live(tmp_path, demo_bundle):
    service = Engine(Settings(mode="live", database=tmp_path / "guard.db", bundle_dir=demo_bundle))
    try:
        with pytest.raises(ValueError, match="replay-only"):
            service.initialize()
    finally:
        service.close()
