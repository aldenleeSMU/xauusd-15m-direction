"""Isolated paper-only worker: public GET data, frozen forecasts, local journal.

This module has no wallet, authentication, signing, funding or order interface.
Public hosts and routes are fixed in code; configuration cannot add a network
destination. Paper settlement uses confirmed market winners, never MT5 labels.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import re
import time
from typing import Callable

import httpx
from fastapi import HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, StrictBool

from .paper_core import PaperLedger
from .read_workers import ReadWorkers

UTC = timezone.utc
log = logging.getLogger(__name__)
HOSTS = frozenset({"gamma-api.polymarket.com", "clob.polymarket.com"})
SLUG = re.compile(r"xau-updown-15m-[0-9]{9,12}\Z")
CONDITION = re.compile(r"0x[0-9a-fA-F]{64}\Z")
TOKEN = re.compile(r"[0-9]{1,100}\Z")
DEFAULTS = {"enabled": True, "initial_balance": 10000, "stake": 100,
            "max_allocated": 500, "min_edge": .03, "simulated_delay_seconds": 1,
            "max_forecast_age_seconds": 20, "min_remaining_seconds": 15,
            "max_book_age_seconds": 3}


def timestamp(value) -> datetime:
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Timestamp must include UTC offset")
    return result.astimezone(UTC)


def outcome_tokens(market: dict) -> dict[str, str]:
    labels, ids = market.get("outcomes"), market.get("clobTokenIds")
    labels = json.loads(labels) if isinstance(labels, str) else labels
    ids = json.loads(ids) if isinstance(ids, str) else ids
    if not isinstance(labels, list) or not isinstance(ids, list) or len(labels) != 2 or len(ids) != 2 or set(labels) != {"Up", "Down"}:
        raise ValueError("Expected exactly mapped Up/Down outcome tokens")
    result = dict(zip(labels, map(str, ids)))
    if len(set(result.values())) != 2 or not all(TOKEN.fullmatch(token) for token in result.values()):
        raise ValueError("Invalid outcome token identifiers")
    return result


class PaperService:
    def __init__(self, root: Path, config: dict, direction_bridge, ledger=None,
                 client: httpx.AsyncClient | None = None, clock: Callable[[], datetime] | None = None):
        self.root = Path(root)
        self.direction = direction_bridge
        self.policy = dict(DEFAULTS)
        policy_file = self.root / "config/m4_7_paper.json"
        if policy_file.exists():
            loaded = json.loads(policy_file.read_text(encoding="utf-8-sig"))
            if not isinstance(loaded, dict):
                raise ValueError("Paper policy must be a JSON object")
            self.policy.update({key: loaded[key] for key in DEFAULTS if key in loaded})
        self.policy.update({key: value for key, value in config.get("paper", {}).items() if key in DEFAULTS})
        # The mandated simulator latency cannot be disabled by configuration.
        self.policy["simulated_delay_seconds"] = max(1, float(self.policy["simulated_delay_seconds"]))
        self.ledger = ledger if ledger is not None else PaperLedger(self.root / "data/normalized/m4_7/paper.sqlite3", self.policy)
        initial = self.ledger.snapshot(limit=1)
        self.enabled = bool(initial.get("enabled", self.policy["enabled"]))
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(3, connect=1),
                                                 trust_env=False, follow_redirects=False,
                                                 limits=httpx.Limits(max_connections=4, max_keepalive_connections=4))
        self._clock = clock or (lambda: datetime.now(UTC))
        self._entry_slots = asyncio.Semaphore(2)
        self._maintenance_slots = asyncio.Semaphore(2)
        self._closed = False
        self._running = False
        self._stop = asyncio.Event()
        self._tasks = []
        self._seen = OrderedDict()
        self._pending_evidence = {}
        self._pending_forecasts = {}
        self._pending_cursor = {"marks": 0, "settlement": 0}
        self.mode = "unavailable"
        self.status = "WAITING" if self.enabled else "PAUSED"
        self.reason = "Waiting for a fresh qualified live checkpoint" if self.enabled else "New paper entries are paused; existing positions continue marking and settling"
        self.last_poll = {"started_at": None, "finished_at": None, "duration_seconds": None}
        self.market = None
        self.maintenance = {"settlement": "WAITING", "marks": "WAITING"}

    async def _get(self, host: str, path: str, *, params=None, maintenance=False) -> dict:
        if host not in HOSTS or not path.startswith("/") or "?" in path or "#" in path or ".." in path:
            raise ValueError("Unsupported public paper-data route")
        if host == "gamma-api.polymarket.com":
            allowed = any(path.startswith(prefix) and SLUG.fullmatch(path[len(prefix):])
                          for prefix in ("/events/slug/", "/markets/slug/")) and not params
        else:
            allowed = ((path == "/book" and isinstance(params, dict) and set(params) == {"token_id"}
                        and TOKEN.fullmatch(str(params["token_id"])))
                       or (path.startswith("/markets/") and CONDITION.fullmatch(path[len("/markets/"):]) and not params))
        if not allowed:
            raise ValueError("Unsupported public paper-data route")
        url = httpx.URL(f"https://{host}{path}")
        if url.host != host or url.scheme != "https" or url.username or url.port not in (None, 443):
            raise ValueError("Unsupported paper-data destination")
        before = self._clock()
        async with self._maintenance_slots if maintenance else self._entry_slots:
            response = await self.client.get(url, params=params, timeout=httpx.Timeout(3, connect=1), follow_redirects=False)
        response.raise_for_status()
        if len(response.content) > 2_000_000:
            raise ValueError("Public paper-data response exceeded size limit")
        value = response.json()
        if not isinstance(value, dict):
            raise ValueError("Unexpected public paper-data object")
        # Keep every original metadata, rules, source timestamp and book hash.
        return {**value, "_requested_at_utc": timestamp(before).isoformat(),
                "_received_at_utc": timestamp(self._clock()).isoformat()}

    async def _market(self, candle: datetime) -> dict:
        slug = f"xau-updown-15m-{int(candle.timestamp())}"
        event = await self._get("gamma-api.polymarket.com", "/events/slug/" + slug)
        if event.get("slug") != slug:
            raise ValueError("Gamma event slug does not match forecast window")
        matching = [m for m in event.get("markets", []) if isinstance(m, dict) and m.get("slug") == slug]
        if len(matching) != 1:
            raise ValueError("Gamma event must contain exactly one matching gold market")
        market = {**matching[0], "_event": event, "_received_at_utc": event["_received_at_utc"]}
        # Never infer protocol from token-field presence.
        version = market.get("version", market.get("marketVersion"))
        if version is not None:
            market["_protocol_version"] = version
        return market

    async def _books(self, tokens: dict[str, str], *, maintenance=False) -> dict:
        async def one(label, asset):
            if not TOKEN.fullmatch(str(asset)):
                raise ValueError("Invalid outcome token identifier")
            return label, await self._get("clob.polymarket.com", "/book", params={"token_id": asset}, maintenance=maintenance)
        values = await asyncio.gather(*(one(label, token) for label, token in tokens.items()))
        return dict(values)

    @staticmethod
    def _state_gate(state: dict, now: datetime) -> str | None:
        if state.get("mode") != "live":
            return "LIVE_ONLY: replay forecasts cannot create paper positions"
        if state.get("status") != "READY":
            return "MODEL_NOT_READY: " + str(state.get("reason") or state.get("status"))
        if state.get("clock", {}).get("verified") is not True:
            return "CLOCK_UNVERIFIED"
        if state.get("parity", {}).get("status") != "PASS":
            return "MODEL_PARITY_UNVERIFIED"
        if "XAUUSD" not in str(state.get("symbol", "")).upper():
            return "UNSUPPORTED_SYMBOL"
        try:
            age = (now - timestamp(state["asof"])).total_seconds()
            if not -1 <= age <= 5:
                return "STALE_MODEL_STATE"
        except (ValueError, KeyError, TypeError):
            return "INVALID_MODEL_STATE_TIMESTAMP"
        return None

    def _remember(self, key):
        self._seen[key] = True
        self._seen.move_to_end(key)
        while len(self._seen) > 5000:
            self._seen.popitem(last=False)

    def _record(self, forecast, market, books, now, reason=None, error=None):
        item = {**forecast, **({"_service_skip_reason": reason} if reason else {}),
                **({"_service_error": error} if error else {})}
        return self.ledger.process_forecast(item, market, books, now)

    def _expire_pending(self, now):
        for key, forecast in list(self._pending_forecasts.items()):
            if (now - timestamp(forecast["source_time"])).total_seconds() > float(self.policy["max_forecast_age_seconds"]):
                self._record(forecast, self._pending_evidence.get(key, {}), {}, now, "FORECAST_EXPIRED")
                self._remember(key)
                self._pending_forecasts.pop(key, None)
                self._pending_evidence.pop(key, None)

    async def poll_once(self):
        started = time.perf_counter()
        before = timestamp(self._clock())
        self.last_poll = {"started_at": before.isoformat(), "finished_at": None, "duration_seconds": None}
        try:
            self._expire_pending(before)
            state = await asyncio.wait_for(self.direction.snapshot(), timeout=4)
            now = timestamp(self._clock())
            if not isinstance(state, dict):
                raise ValueError("Unexpected direction snapshot")
            self.mode = state.get("mode", "unavailable")
            gate = self._state_gate(state, now)
            self.status = "PAUSED" if not self.enabled else "DATA_UNAVAILABLE" if gate else "READY"
            self.reason = ("New paper entries are paused; existing positions continue marking and settling" if not self.enabled else gate or "Experimental MT5-to-Chainlink proxy; only fresh checkpoint forecasts can create paper entries")
            rows = [state.get("latest")] + [x.get("forecast") for x in state.get("timeline", []) if isinstance(x, dict)]
            unique = {}
            for forecast in rows:
                if not isinstance(forecast, dict) or forecast.get("checkpoint") not in (3, 5, 10):
                    continue
                key = (forecast.get("mode"), forecast.get("bundle_digest"), forecast.get("candle_time"), forecast.get("checkpoint"), forecast.get("source_time"))
                unique[key] = forecast
            for key, forecast in sorted(unique.items(), key=lambda pair: str(pair[1].get("source_time", "")), reverse=True):
                if key in self._seen:
                    continue
                market, books, error = self._pending_evidence.get(key, {}), {}, None
                reason = "PAPER_PAUSED" if not self.enabled else gate
                try:
                    candle, source, recorded = (timestamp(forecast[name]) for name in ("candle_time", "source_time", "recorded_at"))
                    if reason is None and (forecast.get("mode") != "live" or forecast.get("quality") != "OK"):
                        reason = "INVALID_LIVE_FORECAST_QUALITY"
                    model = state.get("model") or {}
                    if reason is None and (not model.get("digest") or forecast.get("bundle_digest") != model.get("digest")
                                           or forecast.get("model_version") != model.get("version")):
                        reason = "FORECAST_MODEL_IDENTITY_MISMATCH"
                    age = (now - source).total_seconds()
                    if reason is None and not 0 <= age <= float(self.policy["max_forecast_age_seconds"]):
                        reason = "FORECAST_STALE_OR_FUTURE"
                    if reason is None and source != candle + timedelta(minutes=forecast["checkpoint"]):
                        reason = "FORECAST_CHECKPOINT_WINDOW_MISMATCH"
                    if reason is None and (now >= candle + timedelta(minutes=15) or (state.get("candle") or {}).get("time") != forecast.get("candle_time")):
                        reason = "FORECAST_IS_NOT_CURRENT_CANDLE"
                    # Wait without consuming this forecast until the minimum
                    # post-recording delay has elapsed; no artificial fill time.
                    if reason is None and now < recorded + timedelta(seconds=float(self.policy["simulated_delay_seconds"])):
                        continue
                    if reason is None:
                        market = await self._market(candle)
                        tokens = outcome_tokens(market)
                        books = await self._books(tokens)
                        self.market = {key: market.get(key) for key in ("id", "slug", "question", "conditionId", "eventStartTime", "endDate", "resolutionSource", "version", "active", "closed", "acceptingOrders")}
                        self.market["received_at"] = market["_received_at_utc"]
                        if not self.enabled:
                            reason = "PAPER_PAUSED"
                    now = timestamp(self._clock())
                except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
                    reason = "PUBLIC_DATA_UNAVAILABLE"
                    error = f"{type(exc).__name__}: {exc}"
                    self.status, self.reason = "DATA_UNAVAILABLE", reason + ": " + error
                decisions = self._record(forecast, market, books, now, reason, error)
                if not any(item.get("status") == "pending" for item in decisions):
                    self._remember(key)
                    self._pending_evidence.pop(key, None)
                    self._pending_forecasts.pop(key, None)
                else:
                    self._pending_evidence[key] = market
                    self._pending_forecasts[key] = forecast
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.status = "DATA_UNAVAILABLE"
            self.reason = f"Paper worker unavailable: {type(exc).__name__}: {exc}"
            log.warning("paper_poll_unavailable: %s", self.reason)
        finally:
            finished = timestamp(self._clock())
            self.last_poll.update(finished_at=finished.isoformat(), duration_seconds=max(0, time.perf_counter()-started))

    def _pending_batch(self, kind):
        pending = self.ledger.pending_markets()
        if not pending:
            return []
        start = self._pending_cursor[kind] % len(pending)
        size = min(len(pending), 24)
        self._pending_cursor[kind] = (start + size) % len(pending)
        return (pending[start:] + pending[:start])[:size]

    async def settle_once(self):
        pending = self._pending_batch("settlement")
        async def one(item):
            slug, condition = item.get("slug"), item.get("condition_id", item.get("conditionId"))
            if not isinstance(slug, str) or not SLUG.fullmatch(slug) or not isinstance(condition, str) or not CONDITION.fullmatch(condition):
                raise ValueError("Unexpected persisted paper market identifier")
            market = await self._get("gamma-api.polymarket.com", "/markets/slug/" + slug, maintenance=True)
            if market.get("slug") != slug or market.get("conditionId") != condition:
                raise ValueError("Settlement market identity changed")
            if market.get("closed") is True:
                market["_clob_market"] = await self._get("clob.polymarket.com", "/markets/" + condition, maintenance=True)
            self.ledger.settle_market(market, timestamp(self._clock()))
        results = await asyncio.gather(*(one(item) for item in pending), return_exceptions=True)
        failures = [str(x) for x in results if isinstance(x, Exception)]
        self.maintenance["settlement"] = "; ".join(failures[:2]) if failures else "OK"

    async def mark_once(self):
        tokens = {}
        for item in self._pending_batch("marks"):
            mapped = item.get("tokens", {})
            if isinstance(mapped, dict):
                tokens.update({str(asset): str(asset) for asset in mapped.values() if TOKEN.fullmatch(str(asset))})
        books, failures = {}, []
        async def one(asset):
            return asset, await self._get("clob.polymarket.com", "/book", params={"token_id": asset}, maintenance=True)
        results = await asyncio.gather(*(one(asset) for asset in tokens), return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                failures.append(str(result))
            else:
                books[result[0]] = result[1]
        self.ledger.mark_books(books, timestamp(self._clock()))
        self.maintenance["marks"] = "; ".join(failures[:2]) if failures else "OK"

    async def _loop(self, action, interval):
        while not self._closed:
            try:
                await action()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("paper_maintenance_unavailable: %s", exc)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    async def run(self):
        if self._closed or self._running:
            return
        self._running = True
        self._tasks = [asyncio.create_task(self._loop(self.poll_once, 1)),
                       asyncio.create_task(self._loop(self.settle_once, 15)),
                       asyncio.create_task(self._loop(self.mark_once, 2))]
        try:
            await asyncio.gather(*self._tasks)
        except asyncio.CancelledError:
            if not self._closed:
                raise
        finally:
            for task in self._tasks:
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._running = False

    def snapshot(self, account_id=None, limit=100):
        value = self.ledger.snapshot(account_id=account_id, limit=limit)
        return {**value, "paper_only": True, "enabled": self.enabled, "mode": self.mode,
                "status": "PAUSED" if not self.enabled else self.status, "reason": self.reason,
                "asof": timestamp(self._clock()).isoformat(), "last_poll": self.last_poll,
                "policy": {**self.policy, "settlement_source": "Chainlink XAU/USD",
                           "model_probability_status": "UNVALIDATED_CROSS_FEED_PROXY", "checkpoints": [3,5,10],
                           "models": ["lightgbm", "brownian"]}, "market": self.market,
                "maintenance": self.maintenance}

    def set_enabled(self, enabled: bool):
        self.ledger.set_enabled(enabled)
        self.enabled = bool(enabled)
        self.status = "WAITING" if enabled else "PAUSED"
        self.reason = "Waiting for a fresh qualified live checkpoint" if enabled else "New paper entries are paused; existing positions continue marking and settling"
        return self.snapshot()

    async def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        try:
            if self._owns_client:
                await self.client.aclose()
        finally:
            self.ledger.close()


class PaperControl(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


def install_paper_routes(app, service: PaperService):
    app.state.paper_service = service

    def read_state(account_id, limit):
        # Share overlapping journal reads and serialize the large result in the worker.
        return JSONResponse(jsonable_encoder(service.snapshot(account_id=account_id, limit=limit))).body

    reads = ReadWorkers(read_state, 1, "paper-state")

    @app.get("/api/paper/state")
    async def paper_state(account_id: str | None = Query(default=None, max_length=80),
                          limit: int = Query(default=100, ge=1, le=500)):
        try:
            return Response(await reads.get(account_id, limit), media_type="application/json")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/paper/control")
    async def paper_control(body: PaperControl, request: Request):
        origin, host = request.headers.get("origin"), request.headers.get("host", "")
        if request.headers.get("x-terminal-action") != "1" or (origin and origin != "http://" + host):
            raise HTTPException(403, "LOCAL TERMINAL ACTION REQUIRED")
        return service.set_enabled(body.enabled)

    return reads
