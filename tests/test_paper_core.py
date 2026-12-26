"""Paper-ledger invariants; all market and book inputs are synthetic fixtures."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import sqlite3

import pytest

from paper_sim.paper_core import PaperLedger, SOURCE

UTC = timezone.utc


def inputs(cp=3, offset=0, p_ml=.8, p_base=.2):
    candle = datetime(2026, 1, 5, 9, tzinfo=UTC)+timedelta(minutes=15*offset)
    source = candle+timedelta(minutes=cp)
    now = source+timedelta(seconds=2)
    token_up, token_down = str(1001+offset*2), str(1002+offset*2)
    market = {"version":"v1", "conditionId":f"condition-{offset}",
              "slug":f"xau-updown-15m-{int(candle.timestamp())}",
              "eventStartTime":candle.isoformat(), "endDate":(candle+timedelta(minutes=15)).isoformat(),
              "startDate":(candle-timedelta(days=1)).isoformat(),
              "description":'This resolves to "Up" if Gold is greater than or equal to its start; otherwise "Down". Chainlink XAU/USD.',
              "resolutionSource":SOURCE, "outcomes":'["Up","Down"]',
              "clobTokenIds":json.dumps([token_up,token_down]), "orderPriceMinTickSize":.01,
              "orderMinSize":5, "feeSchedule":{"rate":.07,"exponent":1,"takerOnly":True},
              "active":True,"closed":False,"acceptingOrders":True}
    books = {}
    for name, token, bid, ask in (("Up",token_up,".59",".60"),("Down",token_down,".29",".30")):
        books[name] = {"asset_id":token,"timestamp":str(int(now.timestamp()*1000)),
                       "hash":f"hash-{offset}-{name}","_received_at_utc":now.isoformat(),
                       "bids":[{"price":bid,"size":"10000"}],"asks":[{"price":ask,"size":"10000"}]}
    forecast = {"mode":"live","quality":"OK","checkpoint":cp,"bundle_digest":"frozen-model-123",
                "candle_time":candle.isoformat(),"source_time":source.isoformat(),
                "recorded_at":(source+timedelta(milliseconds=200)).isoformat(),
                "p_up":p_ml,"p_brownian":p_base,"p_raw":.01,"p_brownian_raw":.99}
    return forecast, market, books, now


def account(ledger, account_id="ml_3m"):
    return ledger.snapshot(account_id)["accounts"][0]


def test_six_accounts_independent_models_decimal_fees_and_cash(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    decisions = ledger.process_forecast(f,m,b,n)
    assert [d["status"] for d in decisions] == ["filled","filled"]
    assert [d["selected_outcome"] for d in decisions] == ["Up","Down"]
    assert len(ledger.snapshot()["accounts"]) == 6
    assert account(ledger,"ml_5m")["cash"] == 10000
    for row in ledger.conn.execute("SELECT * FROM positions"):
        shares,cost,fee = map(Decimal,(row["shares"],row["cost"],row["fee"]))
        cash = Decimal(ledger.conn.execute("SELECT cash FROM accounts WHERE id=?",(row["account_id"],)).fetchone()[0])
        assert cash+cost+fee == Decimal("10000")
        assert cost+fee <= 100
        assert cost+fee > Decimal("99.99998")
        assert fee > 0
        assert shares >= 5
    assert account(ledger)["equity"] is None  # no bid liquidation mark yet


def test_repeated_poll_restart_and_changed_bundle_never_reenter_market(tmp_path):
    path = tmp_path/"paper.db"
    ledger = PaperLedger(path)
    f,m,b,n = inputs()
    ledger.process_forecast(f,m,b,n)
    before = account(ledger)["cash"]
    assert all(d["duplicate"] for d in ledger.process_forecast(f,m,b,n))
    ledger.close()
    ledger = PaperLedger(path)
    assert all(d["duplicate"] for d in ledger.process_forecast(f,m,b,n))
    f["bundle_digest"] = "different-model"
    assert all(d["reason"] == "MARKET_ALREADY_ENTERED" for d in ledger.process_forecast(f,m,b,n))
    assert account(ledger)["cash"] == before
    assert len(ledger.snapshot()["trades"]) == 2


def test_atomic_trade_failure_rolls_back_cash_position_and_decision(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    ledger.conn.execute("CREATE TRIGGER fail_trade BEFORE INSERT ON trades BEGIN SELECT RAISE(ABORT,'injected failure'); END")
    with pytest.raises(sqlite3.IntegrityError,match="injected failure"):
        ledger.process_forecast(*inputs())
    assert account(ledger)["cash"] == 10000
    assert ledger.snapshot()["positions"] == []
    assert ledger.snapshot()["decisions"] == []


def test_pause_is_persistent_and_not_replayed_after_resume(tmp_path):
    path = tmp_path/"paper.db"
    ledger = PaperLedger(path)
    ledger.set_enabled(False)
    ledger.close()
    ledger = PaperLedger(path,{"enabled":True})
    assert ledger.snapshot()["enabled"] is False
    assert all(d["reason"] == "PAPER_PAUSED" for d in ledger.process_forecast(*inputs()))
    ledger.set_enabled(True)
    assert all(d["duplicate"] for d in ledger.process_forecast(*inputs()))
    assert ledger.snapshot()["positions"] == []


@pytest.mark.parametrize("mutation,reason",[
    (lambda f,m,b,n:f.update(mode="replay"),"LIVE_FORECAST_REQUIRED"),
    (lambda f,m,b,n:f.update(quality="STALE"),"FORECAST_QUALITY_NOT_OK"),
    (lambda f,m,b,n:f.update(p_up=float("nan")),"NONFINITE_VALUE"),
    (lambda f,m,b,n:m.update(version="v2"),"UNSUPPORTED_MARKET_VERSION"),
    (lambda f,m,b,n:m.update(eventStartTime=(n-timedelta(days=1)).isoformat()),"MARKET_WINDOW_MISMATCH"),
    (lambda f,m,b,n:m.update(resolutionSource="https://other.example/xau"),"UNVERIFIED_RESOLUTION_SOURCE"),
    (lambda f,m,b,n:m.update(description='Chainlink XAU/USD "Up" strictly greater; "Down" otherwise'),"UNVERIFIED_TIE_RULES"),
    (lambda f,m,b,n:m.update(clobTokenIds='["1001","1001"]'),"INVALID_OUTCOME_TOKEN_MAPPING"),
    (lambda f,m,b,n:m.update(acceptingOrders=False),"MARKET_NOT_ACCEPTING_ORDERS"),
    (lambda f,m,b,n:b["Up"].update(bids=[{"price":".61","size":"100"}]),"BOOK_CROSSED"),
    (lambda f,m,b,n:b["Up"].update(asks=[{"price":"NaN","size":"100"}]),"NONFINITE_VALUE"),
    (lambda f,m,b,n:b["Up"].update(asks=[{"price":".605","size":"100"}]),"BOOK_INVALID_DEPTH"),
])
def test_contract_forecast_and_depth_fail_closed(tmp_path,mutation,reason):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    mutation(f,m,b,n)
    decisions = ledger.process_forecast(f,m,b,n)
    assert decisions[0]["reason"] == reason
    assert account(ledger)["cash"] == 10000


def test_listing_date_is_not_window_and_parent_event_window_accepted(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    m["_event"] = {"eventStartTime":m.pop("eventStartTime")}
    assert ledger.process_forecast(f,m,b,n)[0]["status"] == "filled"


def test_simulated_delay_book_timestamp_age_and_retry(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    early = datetime.fromisoformat(f["recorded_at"])+timedelta(milliseconds=500)
    assert ledger.process_forecast(f,m,b,early)[0]["status"] == "pending"
    stale = deepcopy(b)
    stale["Up"]["timestamp"] = str(int((n-timedelta(seconds=4)).timestamp()*1000))
    assert ledger.process_forecast(f,m,stale,n)[0]["reason"] == "BOOK_STALE_OR_FUTURE"
    assert ledger.process_forecast(f,m,b,n)[0]["status"] == "filled"


def test_fresh_http_receipt_does_not_make_old_source_book_executable(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    b["Up"]["timestamp"] = str(int((n-timedelta(seconds=1)).timestamp()*1000))
    assert ledger.process_forecast(f,m,b,n)[0]["reason"] == "AWAITING_DELAYED_BOOK"


def test_expired_forecast_and_operational_gate_never_fill(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    assert ledger.process_forecast(f,m,b,n+timedelta(seconds=21))[0]["reason"] == "FORECAST_EXPIRED"
    f,m,b,n = inputs(offset=1)
    f["_service_skip_reason"] = "CLOCK_UNVERIFIED"
    assert ledger.process_forecast(f,{}, {},n)[0]["reason"] == "CLOCK_UNVERIFIED"
    del f["_service_skip_reason"]
    assert ledger.process_forecast(f,m,b,n)[0]["reason"] == "CLOCK_UNVERIFIED"
    assert ledger.snapshot()["positions"] == []


def test_public_data_error_pending_then_fresh_input_can_fill(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    f["_service_skip_reason"] = "PUBLIC_DATA_UNAVAILABLE"
    assert ledger.process_forecast(f,{}, {},n)[0]["status"] == "pending"
    del f["_service_skip_reason"]
    assert ledger.process_forecast(f,m,b,n)[0]["status"] == "filled"
    assert ledger.conn.execute("SELECT count(*) FROM decisions").fetchone()[0] == 2
    assert ledger.conn.execute("SELECT count(*) FROM decisions WHERE condition_id='missing'").fetchone()[0] == 0


def test_restarted_worker_finalizes_expired_pending_without_backfill(tmp_path):
    path = tmp_path/"paper.db"
    ledger = PaperLedger(path)
    f,m,b,n = inputs()
    f["_service_skip_reason"] = "PUBLIC_DATA_UNAVAILABLE"
    assert ledger.process_forecast(f,{}, {},n)[0]["status"] == "pending"
    ledger.close()
    ledger = PaperLedger(path)
    assert all(d["status"] == "rejected" and d["reason"] == "FORECAST_EXPIRED" for d in ledger.snapshot()["decisions"])
    assert ledger.snapshot()["positions"] == []


def test_two_writers_cannot_duplicate_same_forecast_fill(tmp_path):
    path = tmp_path/"paper.db"
    first,second = PaperLedger(path),PaperLedger(path)
    f,m,b,n = inputs()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(ledger.process_forecast,f,m,b,n) for ledger in (first,second)]
        results = [future.result() for future in futures]
    assert sum(not d.get("duplicate",False) for ds in results for d in ds) == 2
    assert len(first.snapshot()["trades"]) == 2
    assert len(first.snapshot()["positions"]) == 2


@pytest.mark.parametrize("rate",[.04,.07,0])
def test_actual_fee_schedule_and_net_edge(tmp_path,rate):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    m["feeSchedule"]["rate"] = rate
    decisions = ledger.process_forecast(f,m,b,n)
    fill = decisions[0]["details"]["fill"]
    shares = Decimal(fill["shares"])
    fee = (shares*Decimal(str(rate))*Decimal(".6")*Decimal(".4")).quantize(Decimal(".00001"))
    assert Decimal(fill["fee"]) == fee
    assert Decimal(fill["net_edge"]) >= Decimal(".03")


def test_fee_inclusive_edge_and_fok_depth_limits(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs(p_ml=.64,p_base=.64)
    b["Down"].update(bids=[{"price":".39","size":"10000"}],asks=[{"price":".40","size":"10000"}])
    assert ledger.process_forecast(f,m,b,n)[0]["reason"] == "INSUFFICIENT_NET_EDGE"
    f,m,b,n = inputs(offset=1)
    b["Up"]["asks"][0]["size"] = "5"
    assert ledger.process_forecast(f,m,b,n)[0]["reason"] == "INSUFFICIENT_FOK_DEPTH"


def test_minimum_shares_and_allocation_cap(tmp_path):
    small = PaperLedger(tmp_path/"small.db",{"stake":2})
    assert small.process_forecast(*inputs())[0]["reason"] == "BELOW_MINIMUM_SHARES"
    ledger = PaperLedger(tmp_path/"paper.db")
    for offset in range(5):
        assert ledger.process_forecast(*inputs(offset=offset))[0]["status"] == "filled"
    assert ledger.process_forecast(*inputs(offset=5))[0]["reason"] == "ACCOUNT_ALLOCATION_CAP"
    assert account(ledger)["allocated"] <= 500


def test_checkpoints_are_separate_counterfactual_accounts(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    for cp in (3,5,10):
        assert all(d["status"] == "filled" for d in ledger.process_forecast(*inputs(cp=cp)))
    assert all(a["open_positions"] == 1 for a in ledger.snapshot()["accounts"])


def settled_market(m):
    result = deepcopy(m)
    result.update(closed=True,acceptingOrders=False,umaResolutionStatus="resolved",outcomePrices='["1","0"]')
    tokens = json.loads(result["clobTokenIds"])
    result["_clob_market"] = {"closed":True,"condition_id":m["conditionId"],"tokens":[{"token_id":tokens[0],"outcome":"Up","winner":True},
                                        {"token_id":tokens[1],"outcome":"Down","winner":False}]}
    return result


def test_only_explicit_confirmed_venue_resolution_pays_once(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    ledger.process_forecast(f,m,b,n)
    end = datetime.fromisoformat(m["endDate"])
    price_only = deepcopy(m)
    price_only.update(closed=True,outcomePrices='["1","0"]',umaResolutionStatus="resolved")
    assert ledger.settle_market(price_only,end) == 0
    resolved = settled_market(m)
    bad = deepcopy(resolved)
    bad["umaResolutionStatus"] = "proposed"
    assert ledger.settle_market(bad,end) == 0
    assert ledger.settle_market(resolved,end-timedelta(seconds=1)) == 0
    assert ledger.settle_market(resolved,end) == 2
    cash = account(ledger)["cash"]
    assert ledger.settle_market(resolved,end+timedelta(seconds=1)) == 0
    assert account(ledger)["cash"] == cash
    assert account(ledger)["wins"] == 1
    assert account(ledger,"brownian_3m")["losses"] == 1
    assert ledger.pending_markets() == []


def test_bid_mark_outage_is_null_and_preserves_last_known_equity(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    ledger.process_forecast(f,m,b,n)
    now = datetime.now(UTC)
    by_id = {}
    for book in b.values():
        book.update(timestamp=str(int(now.timestamp()*1000)),_received_at_utc=now.isoformat())
        by_id[book["asset_id"]] = book
    ledger.mark_books(by_id,now)
    before = account(ledger)
    assert before["valuation_status"] == "OK"
    assert 9900 < before["equity"] < 10000
    assert before["unrealized_pnl"] < 0
    ledger.mark_books({},now+timedelta(milliseconds=1))
    after = account(ledger)
    assert after["equity"] is None
    assert after["valuation_status"] == "UNAVAILABLE"
    assert after["last_equity"] == before["equity"]
    assert all(p["mark_value"] is None for p in ledger.snapshot()["positions"])


def test_missing_fee_metadata_and_conflicting_settlement_token_fail_closed(tmp_path):
    ledger = PaperLedger(tmp_path/"paper.db")
    f,m,b,n = inputs()
    bad = deepcopy(m)
    del bad["feeSchedule"]
    assert ledger.process_forecast(f,bad,b,n)[0]["status"] == "rejected"
    f["bundle_digest"] = "another"
    ledger.process_forecast(f,m,b,n)
    resolved = settled_market(m)
    resolved["_clob_market"]["tokens"][1]["token_id"] = "99999"
    assert ledger.settle_market(resolved,datetime.fromisoformat(m["endDate"])) == 0
