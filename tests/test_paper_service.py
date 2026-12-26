"""Paper worker integration tests use synthetic public HTTP responses only."""
import asyncio
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest

from paper_sim.paper import PaperService, install_paper_routes, outcome_tokens

UTC = timezone.utc
CANDLE = datetime(2026, 11, 16, 8, 45, tzinfo=UTC)
CONDITION = "0x" + "ab" * 32
SLUG = "xau-updown-15m-1794818700"
TOKENS = {"Up": "1" * 77, "Down": "2" * 77}
SOURCE = "https://data.chain.link/streams/xau-usd-forexprice-streams"


class Clock:
    def __init__(self):
        self.value = CANDLE + timedelta(minutes=5, seconds=2)
    def __call__(self):
        return self.value


def public_market():
    # Synthetic identifiers and prices with a 15-minute window and concise
    # explicit resolution rules for deterministic, offline HTTP simulation.
    return {"id": "7062843", "slug": SLUG, "conditionId": CONDITION, "version": "v1",
        "question": "Gold Up or Down - November16,3:45AM-4AM ET",
        "eventStartTime": CANDLE.isoformat(), "startDate": "2026-11-15T08:46:03Z",
        "endDate": (CANDLE+timedelta(minutes=15)).isoformat(), "resolutionSource": SOURCE,
        "description": '"Up" means Gold XAU/USD end price is greater than or equal to its opening reference. "Down" otherwise. Chainlink supplies XAU/USD prices.',
        "outcomes": json.dumps(["Up", "Down"]), "clobTokenIds": json.dumps(list(TOKENS.values())),
        "active": True, "closed": False, "acceptingOrders": True,
        "orderPriceMinTickSize": .01, "orderMinSize": 5,
        "feeSchedule": {"rate": .07, "exponent": 1, "takerOnly": True}}


class PublicHTTP:
    def __init__(self, clock):
        self.clock = clock
        self.requests = []
        self.failure = False
        self.resolved = False
        self.winner = True
        self.stale = False
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self.handle), trust_env=False)
    def handle(self, request):
        self.requests.append(request)
        assert request.method == "GET"
        assert request.url.host in ("gamma-api.polymarket.com", "clob.polymarket.com")
        assert not request.headers.get("authorization")
        if self.failure:
            raise httpx.ConnectError("offline fixture", request=request)
        market = public_market()
        if self.resolved:
            market.update(closed=True, acceptingOrders=False, umaResolutionStatus="resolved")
        if request.url.path.startswith("/events/slug/"):
            value = {"id": "1393317", "slug": SLUG, "markets": [market], "description": market["description"]}
        elif request.url.path.startswith("/markets/slug/"):
            value = market
        elif request.url.path == "/markets/"+CONDITION:
            value = {"condition_id": CONDITION, "closed": self.resolved,
                     "tokens": [{"outcome": name, "token_id": token, "winner": self.winner and name == "Up"} for name,token in TOKENS.items()]}
        elif request.url.path == "/book":
            token = request.url.params["token_id"]
            name = next(label for label,value in TOKENS.items() if value == token)
            ask = "0.72" if name == "Up" else "0.30"
            bid = "0.70" if name == "Up" else "0.28"
            stamp = self.clock() - timedelta(seconds=10 if self.stale else 0)
            value = {"market": CONDITION, "asset_id": token, "hash": "offline-fixture-book-hash",
                     "timestamp": str(int(stamp.timestamp()*1000)), "tick_size": "0.01", "min_order_size": "5",
                     "bids": [{"price": bid, "size": "1000"}], "asks": [{"price": ask, "size": "1000"}]}
        else:
            raise AssertionError(f"Unexpected route: {request.url}")
        return httpx.Response(200, json=value)


class Bridge:
    def __init__(self, clock):
        self.clock = clock
        self.forecast = {"mode": "live", "quality": "OK", "candle_time": CANDLE.isoformat(), "checkpoint": 5,
            "source_time": (CANDLE+timedelta(minutes=5)).isoformat(),
            "recorded_at": (CANDLE+timedelta(minutes=5, milliseconds=200)).isoformat(),
            "model_version": "1.0.0", "bundle_digest": "frozen-fixture-bundle",
            "p_up": .9, "p_down": .1, "p_brownian": .1, "p_raw": .91, "p_brownian_raw": .09}
        self.overrides = {}
    async def snapshot(self):
        return {"mode": "live", "status": "READY", "asof": self.clock().isoformat(), "symbol": "XAUUSD.demo",
            "clock": {"verified": True}, "parity": {"status": "PASS"},
            "model": {"digest": "frozen-fixture-bundle", "version": "1.0.0"},
            "candle": {"time": CANDLE.isoformat()}, "latest": deepcopy(self.forecast),
            "timeline": [{"checkpoint": 5, "forecast": deepcopy(self.forecast)}], **self.overrides}


@pytest.fixture
def worker(tmp_path):
    clock = Clock()
    http = PublicHTTP(clock)
    bridge = Bridge(clock)
    service = PaperService(tmp_path, {}, bridge, client=http.client, clock=clock)
    yield service, clock, http, bridge
    asyncio.run(service.close())
    asyncio.run(http.client.aclose())


def test_fresh_matching_market_creates_two_independent_paper_accounts_only(worker):
    service, clock, http, bridge = worker
    asyncio.run(service.poll_once())
    state = service.snapshot()
    assert state["paper_only"] and len(state["accounts"]) == 6
    assert len(state["positions"]) == 2
    assert {p["account_id"] for p in state["positions"]} == {"ml_5m", "brownian_5m"}
    assert len(http.requests) == 3  # One event, both outcome books; never an order.
    decision = state["decisions"][0]
    assert decision["details"]["market"]["startDate"].startswith("2026-11-15")
    assert decision["details"]["market"]["eventStartTime"] == CANDLE.isoformat()
    assert decision["details"]["books"]["Up"]["hash"] == "offline-fixture-book-hash"
    assert decision["details"]["books"]["Up"]["_received_at_utc"] == clock().isoformat()
    asyncio.run(service.poll_once())
    assert len(service.snapshot()["positions"]) == 2
    assert len(http.requests) == 3


@pytest.mark.parametrize("change", ["replay", "not_ready", "clock", "parity", "digest", "version", "stale", "future", "old_state"])
def test_unqualified_forecasts_never_fetch_a_book_or_create_positions(worker, change):
    service, clock, http, bridge = worker
    if change == "replay": bridge.overrides["mode"] = "replay"
    if change == "not_ready": bridge.overrides["status"] = "STALE"
    if change == "clock": bridge.overrides["clock"] = {"verified": False}
    if change == "parity": bridge.overrides["parity"] = {"status": "FAIL"}
    if change == "digest": bridge.forecast["bundle_digest"] = "different-model"
    if change == "version": bridge.forecast["model_version"] = "2.0.0"
    if change == "stale": clock.value += timedelta(seconds=30)
    if change == "future": clock.value -= timedelta(seconds=3)
    if change == "old_state": bridge.overrides["asof"] = (clock()-timedelta(seconds=6)).isoformat()
    asyncio.run(service.poll_once())
    state = service.snapshot()
    assert state["positions"] == []
    assert len(state["decisions"]) == 2
    assert all(d["status"] == "rejected" for d in state["decisions"])
    assert http.requests == []


def test_one_second_latency_wait_does_not_consume_forecast(worker):
    service, clock, http, bridge = worker
    clock.value = CANDLE+timedelta(minutes=5, milliseconds=500)
    asyncio.run(service.poll_once())
    assert not service.snapshot()["decisions"] and not http.requests
    clock.value += timedelta(seconds=1)
    asyncio.run(service.poll_once())
    assert len(service.snapshot()["positions"]) == 2


def test_pending_stale_book_can_retry_before_forecast_expiration(worker):
    service, clock, http, bridge = worker
    http.stale = True
    asyncio.run(service.poll_once())
    assert not service.snapshot()["positions"]
    assert all(d["status"] == "pending" for d in service.snapshot()["decisions"])
    http.stale = False
    clock.value += timedelta(seconds=1)
    asyncio.run(service.poll_once())
    assert len(service.snapshot()["positions"]) == 2


def test_network_failure_does_not_propagate_and_can_expire_safely(worker):
    service, clock, http, bridge = worker
    http.failure = True
    asyncio.run(service.poll_once())
    assert service.status == "DATA_UNAVAILABLE"
    assert not service.snapshot()["positions"]
    http.failure = False
    clock.value += timedelta(seconds=1)
    asyncio.run(service.poll_once())
    assert len(service.snapshot()["positions"]) == 2
    assert not any(d["status"] == "pending" for d in service.snapshot()["decisions"])


def test_pending_books_expire_without_a_late_backfilled_entry(worker):
    service, clock, http, bridge = worker
    http.stale = True
    asyncio.run(service.poll_once())
    clock.value += timedelta(seconds=21)
    http.stale = False
    asyncio.run(service.poll_once())
    assert not service.snapshot()["positions"]
    assert all(d["status"] == "rejected" for d in service.snapshot()["decisions"])


def test_pending_forecast_expires_even_if_model_snapshot_disappears(worker):
    service, clock, http, bridge = worker
    http.stale = True
    asyncio.run(service.poll_once())
    bridge.overrides.update(latest=None, timeline=[], status="FORECAST UNAVAILABLE")
    clock.value += timedelta(seconds=21)
    asyncio.run(service.poll_once())
    assert not service.snapshot()["positions"]
    assert all(d["status"] == "rejected" for d in service.snapshot()["decisions"])


def test_settlement_requires_confirmed_winner_and_marks_continue_while_paused(worker):
    service, clock, http, bridge = worker
    asyncio.run(service.poll_once())
    service.set_enabled(False)
    asyncio.run(service.mark_once())
    assert service.snapshot()["enabled"] is False
    # Core snapshots use real wall time and correctly regard this historical
    # fake-clock fixture as stale. The persisted mark proves paused maintenance
    # still ran, without weakening production freshness or inventing zero marks.
    marks = service.ledger.conn.execute("SELECT mark_status,mark_value FROM positions").fetchall()
    assert all(row[0] == "OK" and float(row[1]) > 0 for row in marks)
    clock.value = CANDLE+timedelta(minutes=15, seconds=2)
    asyncio.run(service.settle_once())
    assert all(p["status"] == "open" for p in service.snapshot()["positions"])
    http.resolved = True
    http.winner = False  # Closed and proposed result alone are insufficient.
    asyncio.run(service.settle_once())
    assert all(p["status"] == "open" for p in service.snapshot()["positions"])
    http.winner = True
    asyncio.run(service.settle_once())
    assert all(p["status"] == "settled" for p in service.snapshot()["positions"])
    assert service.snapshot()["enabled"] is False


def test_model_history_is_never_scanned_or_backfilled(worker):
    service, clock, http, bridge = worker
    bridge.overrides.update(latest=None, timeline=[], history=[deepcopy(bridge.forecast)])
    asyncio.run(service.poll_once())
    assert not service.snapshot()["positions"] and not service.snapshot()["decisions"]
    assert not http.requests


def test_public_routes_and_control_reject_injection(worker):
    service, clock, http, bridge = worker
    app = FastAPI()
    install_paper_routes(app, service)
    with TestClient(app) as client:
        assert client.get("/api/paper/state?limit=200").json()["paper_only"]
        assert client.get("/api/paper/state?limit=501").status_code == 422
        assert client.post("/api/paper/control", json={"enabled": False}).status_code == 403
        assert client.post("/api/paper/control", headers={"X-Terminal-Action":"1", "Origin":"https://evil.example"}, json={"enabled":False}).status_code == 403
        headers = {"X-Terminal-Action":"1"}
        assert client.post("/api/paper/control", headers=headers, json={"enabled":False,"url":"https://evil.example"}).status_code == 422
        assert client.post("/api/paper/control", headers=headers, json={"enabled":"false"}).status_code == 422
        assert client.post("/api/paper/control", headers=headers, json={"enabled":False}).json()["enabled"] is False
    assert not http.requests
    with pytest.raises(ValueError):
        asyncio.run(service._get("evil.example", "/book"))
    with pytest.raises(ValueError):
        asyncio.run(service._get("clob.polymarket.com", "/order"))
    with pytest.raises(ValueError):
        asyncio.run(service._get("clob.polymarket.com", "/book", params={"token_id":"https://evil.example"}))
    assert not http.requests


def test_outcome_mapping_uses_labels_not_array_order():
    market = public_market()
    market["outcomes"] = json.dumps(["Down", "Up"])
    market["clobTokenIds"] = json.dumps([TOKENS["Down"], TOKENS["Up"]])
    assert outcome_tokens(market) == TOKENS


def test_worker_run_and_close_are_idempotent(worker):
    service, clock, http, bridge = worker
    async def exercise():
        task = asyncio.create_task(service.run())
        await asyncio.sleep(.02)
        await service.run()  # A duplicate supervisor must not create more loops.
        await service.close()
        await task
        await service.close()
        await service.run()
    asyncio.run(exercise())
    assert service._closed and not service._running
    # Fixture teardown calls close again; the underlying SQLite remains closed once.
