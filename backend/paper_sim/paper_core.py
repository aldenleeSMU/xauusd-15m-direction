"""Local-only prediction-market paper accounting, with immutable input evidence.

No network, wallet, exchange order client or model inference lives here. All cash
and quantities are decimal strings in SQLite. Each account is an independent
counterfactual; a book is never treated as shared executable liquidity.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

from .paper_vendor.models import OrderBook, OrderBookLevel
from .paper_vendor.orderbook import simulate_buy_fill

UTC = timezone.utc
D = Decimal
MONEY = D("0.00001")
QTY = D("0.00000001")
SOURCE = "https://data.chain.link/streams/xau-usd-forexprice-streams"
DEFAULTS = {"initial_balance": 10000, "stake": 100, "max_allocated": 500,
            "min_edge": .03, "simulated_delay_seconds": 1,
            "max_forecast_age_seconds": 20, "min_remaining_seconds": 15,
            "max_book_age_seconds": 3, "enabled": True}
ACCOUNTS = [(f"{model}_{cp}m", model, cp) for model in ("ml", "brownian") for cp in (3, 5, 10)]


class GateError(ValueError):
    """A descriptive, safe paper-entry refusal."""


def _decimal(value: Any) -> Decimal:
    try:
        result = D(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise GateError("NONFINITE_VALUE") from exc
    if not result.is_finite():
        raise GateError("NONFINITE_VALUE")
    return result


def _time(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, (int, float, Decimal)) or (isinstance(value, str) and value.replace(".", "", 1).isdigit()):
        stamp = _decimal(value)
        if stamp > D("100000000000"):
            stamp /= 1000
        try:
            result = datetime.fromtimestamp(float(stamp), UTC)
        except (ValueError, OverflowError, OSError) as exc:
            raise GateError("INVALID_TIMESTAMP") from exc
    else:
        try:
            result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (ValueError, TypeError) as exc:
            raise GateError("INVALID_TIMESTAMP") from exc
    if result.tzinfo is None or result.utcoffset() is None:
        raise GateError("UTC_TIMESTAMP_REQUIRED")
    return result.astimezone(UTC)


def _iso(value: datetime) -> str:
    return _time(value).isoformat()


def _json(value: Any) -> str:
    # Preserve malformed evidence safely without emitting non-standard JSON NaN.
    def safe(item):
        if isinstance(item, float) and not (-float("inf") < item < float("inf")):
            return str(item)
        if isinstance(item, dict):
            return {str(k): safe(v) for k,v in item.items()}
        if isinstance(item, (list,tuple)):
            return [safe(v) for v in item]
        return item
    return json.dumps(safe(value), separators=(",", ":"), sort_keys=True, allow_nan=False, default=str)


def _array(value: Any) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError) as exc:
            raise GateError("INVALID_MARKET_ARRAY") from exc
    if not isinstance(value, list):
        raise GateError("INVALID_MARKET_ARRAY")
    return value


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


class PaperLedger:
    def __init__(self, path: str | Path, config: dict | None = None, *, account_specs=None, startup_time=None):
        self.account_specs = tuple(ACCOUNTS if account_specs is None else account_specs)
        self.config = DEFAULTS | (config or {})
        for key in ("initial_balance", "stake", "max_allocated", "min_edge",
                    "simulated_delay_seconds", "max_forecast_age_seconds",
                    "min_remaining_seconds", "max_book_age_seconds"):
            val = _decimal(self.config[key])
            if val < 0 or (val == 0 and key != "simulated_delay_seconds") or (key == "min_edge" and val >= 1):
                raise ValueError(f"Invalid paper configuration: {key}")
        if _decimal(self.config["stake"]) > _decimal(self.config["max_allocated"]):
            raise ValueError("Paper stake exceeds allocation cap")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), timeout=15, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS accounts(id TEXT PRIMARY KEY,model TEXT NOT NULL,checkpoint INTEGER NOT NULL,
          initial_balance TEXT NOT NULL,cash TEXT NOT NULL,last_equity TEXT,last_equity_at TEXT);
        CREATE TABLE IF NOT EXISTS markets(condition_id TEXT PRIMARY KEY,slug TEXT NOT NULL,start TEXT NOT NULL,
          end TEXT NOT NULL,tokens TEXT NOT NULL,raw TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY,account_id TEXT NOT NULL,
          bundle_digest TEXT NOT NULL,candle_time TEXT NOT NULL,checkpoint INTEGER NOT NULL,
          condition_id TEXT NOT NULL,status TEXT NOT NULL,reason TEXT NOT NULL,created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL,payload TEXT NOT NULL,
          UNIQUE(account_id,bundle_digest,candle_time,checkpoint,condition_id));
        CREATE TABLE IF NOT EXISTS positions(id INTEGER PRIMARY KEY,account_id TEXT NOT NULL,
          condition_id TEXT NOT NULL,slug TEXT NOT NULL,outcome TEXT NOT NULL,asset_id TEXT NOT NULL,
          shares TEXT NOT NULL,cost TEXT NOT NULL,fee TEXT NOT NULL,status TEXT NOT NULL,
          opened_at TEXT NOT NULL,settled_at TEXT,payout TEXT,realized_pnl TEXT,
          mark_value TEXT,mark_status TEXT NOT NULL DEFAULT 'UNAVAILABLE',mark_at TEXT,details TEXT NOT NULL,
          UNIQUE(account_id,condition_id));
        CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY,account_id TEXT NOT NULL,
          condition_id TEXT NOT NULL,position_id INTEGER NOT NULL,side TEXT NOT NULL,
          shares TEXT NOT NULL,price TEXT NOT NULL,amount TEXT NOT NULL,fee TEXT NOT NULL,
          created_at TEXT NOT NULL,details TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS equity_curve(id INTEGER PRIMARY KEY,account_id TEXT NOT NULL,
          timestamp TEXT NOT NULL,equity TEXT,valuation_status TEXT NOT NULL,
          UNIQUE(account_id,timestamp));
        """)
        with self._atomic():
            self.conn.execute("INSERT OR IGNORE INTO settings VALUES('enabled',?)", (_json(bool(self.config["enabled"])),))
            for account_id, model, cp in self.account_specs:
                balance = str(_decimal(self.config["initial_balance"]))
                self.conn.execute("INSERT OR IGNORE INTO accounts(id,model,checkpoint,initial_balance,cash) VALUES(?,?,?,?,?)",
                                  (account_id, model, cp, balance, balance))
            # A restarted worker never backfills a formerly pending entry. Only
            # finalize genuinely expired rows; an active service uses its clock.
            now = _time(startup_time) if startup_time else datetime.now(UTC)
            for row in self.conn.execute("SELECT * FROM decisions WHERE status='pending'").fetchall():
                payload = json.loads(row["payload"])
                try:
                    expired = (now >= _time(payload['candle_time'])+timedelta(minutes=15)-timedelta(seconds=float(self.config['min_remaining_seconds']))) if payload.get('entry_strategy') == 'pullback' else (now-_time(payload.get("recorded_at"))).total_seconds() > float(self.config["max_forecast_age_seconds"])
                except GateError:
                    expired = True
                if expired:
                    reason='SIGNAL_EXPIRED' if payload.get('entry_strategy')=='pullback' else 'FORECAST_EXPIRED'
                    payload.update(status="rejected",reason=reason,updated_at=_iso(now))
                    self.conn.execute("UPDATE decisions SET status='rejected',reason=?,updated_at=?,payload=? WHERE id=?",(reason,_iso(now),_json(payload),row["id"]))

    @contextmanager
    def _atomic(self):
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.conn.commit()
            except BaseException:
                self.conn.rollback()
                raise

    def close(self):
        with self._lock:
            self.conn.close()

    def set_enabled(self, enabled: bool):
        if type(enabled) is not bool:
            raise ValueError("enabled must be boolean")
        with self._atomic():
            self.conn.execute("UPDATE settings SET value=? WHERE key='enabled'", (_json(enabled),))

    def _enabled(self, db=None) -> bool:
        db = self.conn if db is None else db
        return bool(json.loads(db.execute("SELECT value FROM settings WHERE key='enabled'").fetchone()[0]))

    def _market(self, market: dict, candle: datetime | None = None) -> dict:
        event = market.get("_event") or {}
        if not isinstance(event,dict):
            raise GateError("INVALID_MARKET_METADATA")
        def field(name):
            return market.get(name) if market.get(name) is not None else event.get(name)
        if field("version") != "v1":
            raise GateError("UNSUPPORTED_MARKET_VERSION")
        condition = market.get("conditionId")
        slug = market.get("slug")
        if not isinstance(condition, str) or not condition or not isinstance(slug, str) or not slug.startswith("xau-updown-15m-"):
            raise GateError("UNVERIFIED_XAU_MARKET")
        start, end = _time(field("eventStartTime")), _time(field("endDate"))
        if end - start != timedelta(minutes=15) or start.second or start.microsecond or start.minute % 15:
            raise GateError("MARKET_WINDOW_MISMATCH")
        if candle is not None and start != candle:
            raise GateError("MARKET_WINDOW_MISMATCH")
        if field("resolutionSource") != SOURCE:
            raise GateError("UNVERIFIED_RESOLUTION_SOURCE")
        rules = str(field("description") or "").lower()
        if not all(s in rules for s in ("greater than or equal", "chainlink", "xau/usd", '"up"', '"down"')):
            raise GateError("UNVERIFIED_TIE_RULES")
        outcomes, ids = _array(market.get("outcomes")), _array(market.get("clobTokenIds"))
        if len(outcomes) != 2 or set(outcomes) != {"Up", "Down"} or len(ids) != 2 or len(set(map(str, ids))) != 2 or not all(str(i).isdigit() for i in ids):
            raise GateError("INVALID_OUTCOME_TOKEN_MAPPING")
        tokens = dict(zip(outcomes, map(str, ids)))
        tick = _decimal(market.get("orderPriceMinTickSize"))
        min_size = _decimal(market.get("orderMinSize"))
        if tick <= 0 or tick >= 1 or min_size < 5:
            raise GateError("UNKNOWN_TICK_OR_MINIMUM_SIZE")
        schedule = market.get("feeSchedule") or {}
        if not isinstance(schedule,dict):
            raise GateError("UNKNOWN_FEE_SCHEDULE")
        rate = _decimal(schedule.get("rate"))
        if (rate < 0 or rate > 1 or _decimal(schedule.get("exponent")) != 1
                or schedule.get("takerOnly") is not True):
            raise GateError("UNKNOWN_FEE_SCHEDULE")
        return {"condition_id": condition, "slug": slug, "start": start, "end": end,
                "tokens": tokens, "tick": tick, "min_size": min_size, "rate": rate}

    def _book(self, raw: dict, token: str, now: datetime, earliest: datetime | None = None, tick: Decimal | None = None) -> dict:
        if not isinstance(raw, dict) or str(raw.get("asset_id", "")) != token or not isinstance(raw.get("hash"), str) or not raw["hash"].strip():
            raise GateError("BOOK_ID_OR_HASH_MISSING")
        source, received = _time(raw.get("timestamp")), _time(raw.get("_received_at_utc"))
        limit = float(self.config["max_book_age_seconds"])
        for stamp in (source, received):
            age = (now - stamp).total_seconds()
            if age < -1 or age > limit:
                raise GateError("BOOK_STALE_OR_FUTURE")
        if source > received + timedelta(seconds=1):
            raise GateError("BOOK_TIMESTAMP_INCONSISTENT")
        if earliest and (received < earliest or source < earliest):
            raise GateError("AWAITING_DELAYED_BOOK")
        sides = {}
        for side in ("bids", "asks"):
            if not isinstance(raw.get(side), list) or not raw[side]:
                raise GateError("BOOK_EMPTY")
            levels = []
            for level in raw[side]:
                if not isinstance(level, dict):
                    raise GateError("BOOK_INVALID_DEPTH")
                price, size = _decimal(level.get("price")), _decimal(level.get("size"))
                if price <= 0 or price >= 1 or size <= 0 or (tick and price % tick != 0):
                    raise GateError("BOOK_INVALID_DEPTH")
                levels.append((price, size))
            # Aggregate repeated prices so a level can never be counted twice.
            aggregate = {}
            for price, size in levels:
                aggregate[price] = aggregate.get(price, D(0)) + size
            sides[side] = sorted(aggregate.items(), reverse=side == "bids")
        if sides["bids"][0][0] >= sides["asks"][0][0]:
            raise GateError("BOOK_CROSSED")
        return sides | {"source_time": _iso(source), "received_at": _iso(received), "hash": raw["hash"], "asset_id": token}

    @staticmethod
    def _fee(price: Decimal, shares: Decimal, rate: Decimal) -> Decimal:
        return (shares * rate * price * (1 - price)).quantize(MONEY, rounding=ROUND_HALF_UP)

    def _fill(self, book: dict, probability: Decimal, market: dict, *, enforce_edge=True, price_limit=None) -> dict:
        budget, edge = _decimal(self.config["stake"]), _decimal(self.config["min_edge"])
        rate = market["rate"]
        # Every used level must independently satisfy the net edge, including fees.
        eligible = [(p, n) for p, n in book["asks"] if (not enforce_edge or probability - p - rate*p*(1-p) >= edge)
                    and (price_limit is None or p <= _decimal(price_limit))]
        if not eligible:
            raise GateError("LIMIT_NOT_REACHED" if price_limit is not None else "INSUFFICIENT_NET_EDGE")
        remaining, fills = budget, []
        for price, available in eligible:
            unit = price + rate * price * (1-price)
            shares = min(available, remaining / unit).quantize(QTY, rounding=ROUND_DOWN)
            if shares <= 0:
                break
            fee = self._fee(price, shares, rate)
            # A rounded fee can exceed the algebraic estimate by half a fee unit.
            if price * shares + fee > remaining:
                shares = max(D(0), ((remaining - fee) / price).quantize(QTY, rounding=ROUND_DOWN))
                fee = self._fee(price, shares, rate)
            if shares <= 0:
                break
            cost = price * shares
            fills.append({"price": price, "shares": shares, "cost": cost, "fee": fee})
            remaining -= cost + fee
            if remaining < D(".00002"):
                break
        if not fills or remaining > D(".00002"):
            raise GateError("INSUFFICIENT_FOK_DEPTH")
        shares = sum((f["shares"] for f in fills), D(0))
        cost = sum((f["cost"] for f in fills), D(0))
        fee = sum((f["fee"] for f in fills), D(0))
        if shares < market["min_size"]:
            raise GateError("BELOW_MINIMUM_SHARES")
        net_edge = probability - (cost+fee)/shares
        if (enforce_edge and net_edge < edge) or cost+fee > budget:
            raise GateError("INSUFFICIENT_NET_EDGE")
        # Pinned upstream pure walker independently checks the exact same depth.
        vendor_book = OrderBook(bids=[OrderBookLevel(float(p),float(n)) for p,n in book["bids"]],
                                asks=[OrderBookLevel(float(p),float(n)) for p,n in book["asks"]])
        check = simulate_buy_fill(vendor_book, float(cost), 0, "fok", max_price=float(eligible[-1][0]), fee_rate=float(rate))
        if not check.filled or abs(check.total_shares-float(shares)) > 1e-6:
            raise GateError("FOK_DEPTH_CHECK_FAILED")
        return {"shares": shares, "cost": cost, "fee": fee, "total": cost+fee,
                "price": cost/shares, "net_edge": net_edge, "fills": fills,
                "max_price": eligible[-1][0], "unspent_budget": remaining}

    def process_forecast(self, forecast: dict, market: dict, books: dict, now: datetime) -> list[dict]:
        now = _time(now)
        try:
            cp = int(forecast.get("checkpoint"))
        except (ValueError, TypeError):
            return []
        if cp not in (3, 5, 10):
            return []
        result = []
        for account_id, model, checkpoint in self.account_specs:
            if checkpoint == cp:
                result.append(self._process_one(account_id, model, forecast, market, books, now))
        return result

    def _process_one(self, account_id: str, model: str, forecast: dict, market: dict, books: dict, now: datetime, *, strategy=None) -> dict:
        # Safe deterministic strings allow even malformed input refusals to be journalled.
        digest = str(forecast.get("bundle_digest") or "missing")
        candle_key = str(forecast.get("candle_time") or "missing")
        condition = str(market.get("conditionId") or "missing")
        cp = int(forecast["checkpoint"])
        payload = {"account_id": account_id, "model": model, "checkpoint": cp,
                   "candle_time": candle_key, "source_time": forecast.get("source_time"),
                   "recorded_at": forecast.get("recorded_at"), "bundle_digest": digest,
                   "condition_id": condition, "slug": market.get("slug"),
                   "created_at": _iso(now), "p_up": None, "probability": None,
                   "selected_outcome": None, "net_edge": None,
                   "details": {"forecast": forecast, "market": market, "books": books,
                               "proxy_probability": True, "counterfactual_independent_account": True}}
        if strategy:
            payload.update(entry_strategy=strategy['mode'],limit_price=strategy.get('limit_price'),
                           direction_only=True,edge_filter_enabled=False)
        with self._atomic():
            previous = self.conn.execute("SELECT * FROM decisions WHERE account_id=? AND bundle_digest=? AND candle_time=? AND checkpoint=? AND condition_id=?",
                                         (account_id, digest, candle_key, cp, condition)).fetchone()
            if not previous:
                previous = self.conn.execute("SELECT * FROM decisions WHERE account_id=? AND bundle_digest=? AND candle_time=? AND checkpoint=? AND condition_id='missing'",
                                             (account_id,digest,candle_key,cp)).fetchone()
            if not previous and condition == "missing":
                previous = self.conn.execute("SELECT * FROM decisions WHERE account_id=? AND bundle_digest=? AND candle_time=? AND checkpoint=? ORDER BY id LIMIT 1",
                                             (account_id,digest,candle_key,cp)).fetchone()
                if previous:
                    condition = previous["condition_id"]
                    payload["condition_id"] = condition
            if previous and previous["status"] != "pending":
                return json.loads(previous["payload"]) | {"duplicate": True}
            status, reason, info, fill, outcome = "rejected", "UNKNOWN", None, None, None
            try:
                if forecast.get("_service_skip_reason") and forecast["_service_skip_reason"] != "PUBLIC_DATA_UNAVAILABLE":
                    raise GateError(str(forecast["_service_skip_reason"]))
                if not self._enabled():
                    raise GateError("PAPER_PAUSED")
                if forecast.get("mode") != "live":
                    raise GateError("LIVE_FORECAST_REQUIRED")
                if forecast.get("quality") != "OK":
                    raise GateError("FORECAST_QUALITY_NOT_OK")
                if digest == "missing":
                    raise GateError("MODEL_BUNDLE_DIGEST_MISSING")
                candle = _time(forecast.get("candle_time"))
                recorded, source = _time(forecast.get("recorded_at")), _time(forecast.get("source_time"))
                if source != candle + timedelta(minutes=cp) or recorded < source or recorded > source+timedelta(seconds=10):
                    raise GateError("FORECAST_TIMING_INVALID")
                age = (now-recorded).total_seconds()
                if age < 0:
                    raise GateError("FORECAST_FROM_FUTURE")
                if (not strategy or strategy['mode'] != 'pullback') and age > float(self.config["max_forecast_age_seconds"]):
                    raise GateError("FORECAST_EXPIRED")
                if age < float(self.config["simulated_delay_seconds"]):
                    raise GateError("AWAITING_DELAYED_BOOK")
                if forecast.get("_service_skip_reason") == "PUBLIC_DATA_UNAVAILABLE":
                    raise GateError("PUBLIC_DATA_UNAVAILABLE")
                info = self._market(market, candle)
                if (info["end"]-now).total_seconds() < float(self.config["min_remaining_seconds"]):
                    raise GateError("INSUFFICIENT_TIME_REMAINING")
                if market.get("active") is not True or market.get("closed") is not False or market.get("acceptingOrders") is not True:
                    raise GateError("MARKET_NOT_ACCEPTING_ORDERS")
                probability_up = _decimal(forecast.get("p_up") if model == "ml" else forecast.get("p_brownian"))
                if probability_up < 0 or probability_up > 1:
                    raise GateError("INVALID_CALIBRATED_PROBABILITY")
                payload["p_up"] = float(probability_up)
                if self.conn.execute("SELECT 1 FROM positions WHERE account_id=? AND condition_id=?", (account_id, condition)).fetchone():
                    raise GateError("MARKET_ALREADY_ENTERED")
                if self.conn.execute("SELECT 1 FROM positions WHERE account_id=? AND asset_id IN (?,?)", (account_id,*info["tokens"].values())).fetchone():
                    raise GateError("TOKEN_LIQUIDITY_ALREADY_USED")
                candidates, errors = [], []
                direction = 'Up' if probability_up >= D('.5') else 'Down'
                names = (direction,) if strategy else ('Up','Down')
                validated_books = {name: self._book(books.get(name), info["tokens"][name], now,
                                  recorded+timedelta(seconds=float(self.config["simulated_delay_seconds"])), info["tick"])
                                   for name in names}
                probabilities = [("Up", probability_up), ("Down", 1-probability_up)]
                if strategy:
                    probabilities = [item for item in probabilities if item[0] == direction]
                    payload.update(selected_outcome=direction,probability=float(probabilities[0][1]),
                                   observed_best_ask=float(validated_books[direction]['asks'][0][0]))
                probabilities.sort(key=lambda v:v[1]-validated_books[v[0]]["asks"][0][0]*(1+info["rate"]*(1-validated_books[v[0]]["asks"][0][0])),reverse=True)
                for candidate, probability in probabilities:
                    try:
                        book = validated_books[candidate]
                        candidate_fill = self._fill(book, probability, info,enforce_edge=not bool(strategy),
                                                    price_limit=strategy.get('limit_price') if strategy else None)
                        candidates.append((candidate_fill["net_edge"], candidate, probability, book, candidate_fill))
                    except GateError as exc:
                        errors.append(str(exc))
                if not candidates:
                    # A valid book with insufficient edge is a terminal decision;
                    # transient missing/stale evidence can be retried until expiry.
                    raise GateError(errors[0])
                _, outcome, probability, book, fill = max(candidates, key=lambda x: x[0])
                payload.update(selected_outcome=outcome, probability=float(probability), net_edge=float(fill["net_edge"]),
                               shares=float(fill["shares"]),vwap=float(fill["price"]),price=float(fill["price"]),
                               cost=float(fill["cost"]),total_cost=float(fill["total"]),fee=float(fill["fee"]))
                payload["details"].update(validated_book=book, fill=fill, fee_schedule=market["feeSchedule"])
                account = self.conn.execute("SELECT cash FROM accounts WHERE id=?", (account_id,)).fetchone()
                cash = _decimal(account["cash"])
                allocated = sum((_decimal(row[0]) + _decimal(row[1]) for row in self.conn.execute("SELECT cost,fee FROM positions WHERE account_id=? AND status='open'", (account_id,))), D(0))
                if fill["total"] > cash:
                    raise GateError("INSUFFICIENT_PAPER_CASH")
                if allocated+fill["total"] > _decimal(self.config["max_allocated"]):
                    raise GateError("ACCOUNT_ALLOCATION_CAP")
                self.conn.execute("INSERT INTO markets VALUES(?,?,?,?,?,?) ON CONFLICT(condition_id) DO NOTHING",
                                  (condition, info["slug"], _iso(info["start"]), _iso(info["end"]), _json(info["tokens"]), _json(market)))
                self.conn.execute("UPDATE accounts SET cash=? WHERE id=?", (str(cash-fill["total"]), account_id))
                position = self.conn.execute("INSERT INTO positions(account_id,condition_id,slug,outcome,asset_id,shares,cost,fee,status,opened_at,details) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                                             (account_id, condition, info["slug"], outcome, info["tokens"][outcome], str(fill["shares"]), str(fill["cost"]), str(fill["fee"]), "open", _iso(now), _json(payload)))
                self.conn.execute("INSERT INTO trades(account_id,condition_id,position_id,side,shares,price,amount,fee,created_at,details) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                  (account_id, condition, position.lastrowid, "buy", str(fill["shares"]), str(fill["price"]), str(fill["cost"]), str(fill["fee"]), _iso(now), _json(payload)))
                status, reason = "filled", "PAPER_FOK_FILLED"
            except GateError as exc:
                reason = str(exc)
                if reason in {"AWAITING_DELAYED_BOOK", "BOOK_STALE_OR_FUTURE", "BOOK_ID_OR_HASH_MISSING", "BOOK_EMPTY", "PUBLIC_DATA_UNAVAILABLE"}:
                    status = "pending"
                if strategy and strategy['mode'] == 'pullback' and reason in {'LIMIT_NOT_REACHED','INSUFFICIENT_FOK_DEPTH'}:
                    status = 'pending'
            payload.update(status=status, reason=reason, updated_at=_iso(now))
            if previous:
                payload["created_at"] = previous["created_at"]
                self.conn.execute("UPDATE decisions SET condition_id=?,status=?,reason=?,updated_at=?,payload=? WHERE id=?", (condition,status,reason,_iso(now),_json(payload),previous["id"]))
            else:
                self.conn.execute("INSERT INTO decisions(account_id,bundle_digest,candle_time,checkpoint,condition_id,status,reason,created_at,updated_at,payload) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                  (account_id,digest,candle_key,cp,condition,status,reason,_iso(now),_iso(now),_json(payload)))
        return json.loads(_json(payload))

    def pending_markets(self) -> list[dict]:
        with self._lock:
            return [{"condition_id": row["condition_id"], "slug": row["slug"], "start": row["start"], "end": row["end"],
                     "tokens": json.loads(row["tokens"])} for row in self.conn.execute("SELECT * FROM markets WHERE condition_id IN (SELECT condition_id FROM positions WHERE status='open')")]

    def settle_market(self, market: dict, now: datetime) -> int:
        now = _time(now)
        try:
            info = self._market(market)
        except GateError:
            return 0
        clob = market.get("_clob_market") or {}
        if clob and (clob.get("closed") is not True or clob.get("condition_id") != info["condition_id"] or clob.get("is_50_50_outcome") is True):
            return 0
        status = market.get("umaResolutionStatus") or clob.get("uma_resolution_status")
        if market.get("closed") is not True or status != "resolved" or now < info["end"]:
            return 0
        tokens = clob.get("tokens") or market.get("tokens") or []
        if not isinstance(tokens, list):
            return 0
        winners = [t for t in tokens if isinstance(t, dict) and t.get("winner") is True]
        if len(winners) != 1:
            return 0
        winner = winners[0]
        outcome = winner.get("outcome")
        if outcome not in info["tokens"] or str(winner.get("token_id", "")) != info["tokens"][outcome]:
            return 0
        # Exactly one winner, and explicit non-winning token metadata for the other.
        if (len(tokens) != 2 or not all(isinstance(t,dict) for t in tokens)
                or any(t.get("winner") is not False for t in tokens if t is not winner)
                or {str(t.get("token_id")):t.get("outcome") for t in tokens} != {token:name for name,token in info["tokens"].items()}):
            return 0
        count = 0
        with self._atomic():
            stored = self.conn.execute("SELECT start,end,tokens FROM markets WHERE condition_id=?",(info["condition_id"],)).fetchone()
            if stored is None or _time(stored["start"]) != info["start"] or _time(stored["end"]) != info["end"] or json.loads(stored["tokens"]) != info["tokens"]:
                return 0
            rows = self.conn.execute("SELECT * FROM positions WHERE condition_id=? AND status='open'", (info["condition_id"],)).fetchall()
            for position in rows:
                shares = _decimal(position["shares"])
                payout = shares if position["outcome"] == outcome else D(0)
                pnl = payout-_decimal(position["cost"])-_decimal(position["fee"])
                cash = _decimal(self.conn.execute("SELECT cash FROM accounts WHERE id=?", (position["account_id"],)).fetchone()[0])
                self.conn.execute("UPDATE accounts SET cash=? WHERE id=?", (str(cash+payout),position["account_id"]))
                self.conn.execute("UPDATE positions SET status='settled',settled_at=?,payout=?,realized_pnl=?,mark_value=?,mark_status='SETTLED',mark_at=? WHERE id=?",
                                  (_iso(now),str(payout),str(pnl),str(payout),_iso(now),position["id"]))
                self.conn.execute("INSERT INTO trades(account_id,condition_id,position_id,side,shares,price,amount,fee,created_at,details) VALUES(?,?,?,?,?,?,?,?,?,?)",
                                  (position["account_id"],info["condition_id"],position["id"],"settlement",str(shares),"1" if payout else "0",str(payout),"0",_iso(now),_json({"confirmed_venue_resolution":market,"winner":outcome})))
                count += 1
            self._record_equities(now)
        return count

    def mark_books(self, books: dict, now: datetime):
        now = _time(now)
        with self._atomic():
            for position in self.conn.execute("SELECT * FROM positions WHERE status='open'").fetchall():
                try:
                    market_row = self.conn.execute("SELECT raw FROM markets WHERE condition_id=?", (position["condition_id"],)).fetchone()
                    info = self._market(json.loads(market_row[0]))
                    book = self._book(books.get(position["asset_id"]), position["asset_id"], now, tick=info["tick"])
                    remaining, value = _decimal(position["shares"]), D(0)
                    for price, available in book["bids"]:
                        shares = min(remaining, available)
                        value += price*shares-self._fee(price,shares,info["rate"])
                        remaining -= shares
                        if remaining <= 0:
                            break
                    if remaining > 0:
                        raise GateError("INSUFFICIENT_LIQUIDATION_DEPTH")
                    self.conn.execute("UPDATE positions SET mark_value=?,mark_status='OK',mark_at=? WHERE id=?", (str(value),_iso(now),position["id"]))
                except GateError as exc:
                    state = "STALE" if "STALE" in str(exc) else "UNAVAILABLE"
                    self.conn.execute("UPDATE positions SET mark_value=NULL,mark_status=?,mark_at=? WHERE id=?", (state,_iso(now),position["id"]))
            self._record_equities(now)

    def _account_state(self, account: sqlite3.Row, now: datetime | None = None, *, db=None) -> dict:
        db = self.conn if db is None else db
        positions = db.execute("SELECT * FROM positions WHERE account_id=?", (account["id"],)).fetchall()
        opened = [p for p in positions if p["status"] == "open"]
        cash = _decimal(account["cash"])
        allocated = sum((_decimal(p["cost"])+_decimal(p["fee"]) for p in opened), D(0))
        status = "OK"
        for p in opened:
            if p["mark_status"] != "OK" or p["mark_value"] is None:
                status = "STALE" if p["mark_status"] == "STALE" else "UNAVAILABLE"
                break
            if now and (now-_time(p["mark_at"])).total_seconds() > float(self.config["max_book_age_seconds"]):
                status = "STALE"
                break
        value = sum((_decimal(p["mark_value"]) for p in opened), D(0)) if status == "OK" else None
        settled = [p for p in positions if p["status"] == "settled"]
        realized = sum((_decimal(p["realized_pnl"]) for p in settled), D(0))
        return {"id": account["id"], "label": f"{'LightGBM' if account['model']=='ml' else 'Brownian'} · {account['checkpoint']}m",
                "model": account["model"], "checkpoint": account["checkpoint"], "initial_balance": float(account["initial_balance"]),
                "cash": float(cash), "allocated": float(allocated), "equity": float(cash+value) if value is not None else None,
                "valuation_status": status, "last_equity": _number(account["last_equity"]), "last_equity_at": account["last_equity_at"],
                "realized_pnl": float(realized), "unrealized_pnl": float(value-allocated) if value is not None else None,
                "open_positions": len(opened), "settled_positions": len(settled), "total_trades": len(positions),
                "wins": sum(_decimal(p["payout"]) > 0 for p in settled), "losses": sum(_decimal(p["payout"]) == 0 for p in settled),
                "fees": float(sum((_decimal(p["fee"]) for p in positions), D(0)))}

    def _record_equities(self, now: datetime):
        for account in self.conn.execute("SELECT * FROM accounts").fetchall():
            state = self._account_state(account, now)
            if state["equity"] is not None:
                self.conn.execute("UPDATE accounts SET last_equity=?,last_equity_at=? WHERE id=?", (str(state["equity"]),_iso(now),account["id"]))
            recent = self.conn.execute("SELECT timestamp,valuation_status FROM equity_curve WHERE account_id=? ORDER BY id DESC LIMIT 1",(account["id"],)).fetchone()
            if recent is None or (now-_time(recent[0])).total_seconds() >= 30 or recent[1] != state["valuation_status"]:
                self.conn.execute("INSERT OR IGNORE INTO equity_curve(account_id,timestamp,equity,valuation_status) VALUES(?,?,?,?)",
                                  (account["id"],_iso(now),None if state["equity"] is None else str(state["equity"]),state["valuation_status"]))

    @contextmanager
    def _read_snapshot(self):
        # WAL readers get a coherent view without holding the writer's Python lock.
        if str(self.path) == ":memory:":
            with self._lock:
                yield self.conn
            return
        with closing(sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro", uri=True, timeout=15)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            yield db

    def snapshot(self, account_id: str | None = None, limit: int = 100) -> dict:
        with self._read_snapshot() as db:
            return self._snapshot(db, account_id, limit)

    def _snapshot(self, db, account_id, limit):
        if account_id is not None and account_id not in {a[0] for a in self.account_specs}:
            raise ValueError("Unknown paper account")
        limit = max(1,min(int(limit),1000))
        where, values = (" WHERE account_id=?",(account_id,)) if account_id else ("",())
        now = datetime.now(UTC)
        accounts = db.execute("SELECT * FROM accounts"+(" WHERE id=?" if account_id else "")+" ORDER BY model,checkpoint",values).fetchall()
        positions = []
        for row in db.execute("SELECT * FROM positions"+where+" ORDER BY id DESC LIMIT ?",values+(limit,)):
            item = dict(row)
            for key in ("shares","cost","fee","payout","realized_pnl","mark_value"):
                item[key] = _number(item[key])
            if item["status"] == "open" and item["mark_status"] == "OK" and (not item["mark_at"] or (now-_time(item["mark_at"])).total_seconds() > float(self.config["max_book_age_seconds"])):
                item["mark_status"], item["mark_value"] = "STALE", None
            item["unrealized_pnl"] = item["mark_value"]-item["cost"]-item["fee"] if item["status"] == "open" and item["mark_status"] == "OK" and item["mark_value"] is not None else None
            item["details"] = json.loads(item["details"])
            positions.append(item)
        trades = []
        for row in db.execute("SELECT * FROM trades"+where+" ORDER BY id DESC LIMIT ?",values+(limit,)):
            item = dict(row)
            for key in ("shares","price","amount","fee"):
                item[key] = _number(item[key])
            item["details"] = json.loads(item["details"])
            item.update(outcome=item["details"].get("selected_outcome"),model=item["details"].get("model"),
                        checkpoint=item["details"].get("checkpoint"),source_time=item["details"].get("source_time"),
                        recorded_at=item["details"].get("recorded_at"),bundle_digest=item["details"].get("bundle_digest"))
            trades.append(item)
        decisions = [json.loads(row[0]) for row in db.execute("SELECT payload FROM decisions"+where+" ORDER BY id DESC LIMIT ?",values+(limit,))]
        curves = [{"account_id":row[0],"timestamp":row[1],"equity":_number(row[2]),"valuation_status":row[3]} for row in db.execute("SELECT account_id,timestamp,equity,valuation_status FROM equity_curve"+where+" ORDER BY id DESC LIMIT ?",values+(limit*len(self.account_specs),))]
        return {"enabled": self._enabled(db), "paper_only": True, "accounts": [self._account_state(a,now,db=db) for a in accounts],
                "positions":positions,"trades":trades,"decisions":decisions,"equity_curve":list(reversed(curves)),
                "risk": {k:v for k,v in self.config.items() if k != "enabled"},
                "limitations":["MT5 model probabilities are uncalibrated proxies for the Chainlink venue outcome.",
                               "Independent paper accounts reuse public liquidity counterfactually; balances are not additive.",
                               "Snapshot taker fills include fees but do not model queue position or venue market impact.",
                               "Settlement requires explicit confirmed venue winners; MT5 labels never settle these positions."]}
