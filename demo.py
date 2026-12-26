"""Run the complete replay pipeline on simulated prices with a disposable fit."""
import argparse
from datetime import timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

from xauusd.config import Settings
from xauusd.service import Engine
from xauusd.synthetic import make_demo_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Start the replay API on localhost:8000")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="xauusd-demo-") as temp:
        root = Path(temp)
        settings = Settings(bundle_dir=make_demo_bundle(root / "bundle"), database=root / "demo.db")
        print("Synthetic XAUUSD replay | simulated quotes and a temporary model")
        if args.serve:
            import uvicorn
            from xauusd.api import create_app
            uvicorn.run(create_app(settings), host="127.0.0.1", port=8000)
            return
        engine = Engine(settings)
        try:
            engine.initialize()
            print(f"Replay checks: {engine.parity['status']} on {engine.parity['rows']} checkpoint rows")
            print("Elapsed     P(Up) LightGBM    P(Up) Brownian")
            engine.advance(engine.replay_start + timedelta(minutes=14))
            for f in reversed(engine.snapshot()["history"]):
                print(f"{f['checkpoint']:>4} min {f['p_up']:>16.2%} {f['p_brownian']:>17.2%}")
            engine.advance(engine.replay_start + timedelta(minutes=15))
            print("Simulated candle outcome:", engine.history()[0]["actual"])
        finally:
            engine.close()


if __name__ == "__main__":
    main()
