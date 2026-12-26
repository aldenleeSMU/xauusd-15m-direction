"""Bounded read-only MT5 connection evidence, independent of inference gating."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .config import Settings


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--output",type=Path,default=Path("evidence/mt5_probe.json"))
    args=p.parse_args()
    if not args.worker:
        import subprocess
        import sys
        command=[sys.executable,"-m","xauusd.probe","--worker","--output",str(args.output)]
        if args.config: command += ["--config",args.config]
        try:
            completed=subprocess.run(command,timeout=20,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if args.output.exists():
                print(args.output.read_text(encoding="utf-8"))
            return completed.returncode
        except subprocess.TimeoutExpired:
            report={"status":"UNAVAILABLE","checked_at_utc":datetime.now(timezone.utc).isoformat(),
                    "reason":"MT5 native initialization exceeded the bounded 20-second probe timeout",
                    "scope":"Read-only connectivity only. Live acceptance has not been established."}
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
            print(json.dumps(report,indent=2))
            return 1
    settings=Settings.load(args.config)
    import MetaTrader5 as mt5
    report={"checked_at_utc":datetime.now(timezone.utc).isoformat(),"status":"UNAVAILABLE","observations":[],
            "scope":"Read-only terminal connectivity. Does not establish historical-vendor price or clock parity."}
    try:
        kwargs={"timeout":5000}
        if settings.raw.get("mt5_terminal_path"):
            kwargs["path"]=settings.raw["mt5_terminal_path"]
        if not mt5.initialize(**kwargs):
            raise ConnectionError(f"initialize: {mt5.last_error()}")
        candidates=[s.name for s in (mt5.symbols_get() or []) if "XAUUSD" in s.name.upper().replace("/", "")]
        report["symbols"]=candidates
        symbol=settings.raw.get("mt5_symbol") or (candidates[0] if len(candidates)==1 else None)
        if not symbol:
            raise ValueError("Select one discovered XAUUSD symbol in config.json")
        report["symbol"]=symbol
        mt5.symbol_select(symbol,True)
        for i in range(3):
            terminal=mt5.terminal_info()
            tick=mt5.symbol_info_tick(symbol)
            if not terminal or not terminal.connected or not tick:
                raise ConnectionError("MT5 terminal/feed is not connected")
            now=datetime.now(timezone.utc)
            source=datetime.fromtimestamp(tick.time_msc/1000,timezone.utc)
            report["observations"].append({"observed_at":now.isoformat(),"source_timestamp":source.isoformat(),
                "age_seconds":(now-source).total_seconds(),"bid":tick.bid,"ask":tick.ask})
            if i<2: time.sleep(1)
        report["status"]="CONNECTED_READ_ONLY"
    except Exception as exc:
        report["reason"]=str(exc)
    finally:
        mt5.shutdown()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return 0 if report["status"]=="CONNECTED_READ_ONLY" else 1


if __name__=="__main__":
    raise SystemExit(main())
