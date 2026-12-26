"""Forward-only direction and pullback experiments with executable book fixtures."""
import asyncio
from copy import deepcopy
from datetime import timedelta
import json

import httpx
import pytest

from paper_sim.paper_core import PaperLedger
from paper_sim.paper_experiments import DirectionLedger,DirectionExperiments,STRATEGIES,PaperSuite
from test_paper_core import inputs
from test_paper_service import Clock,Bridge,PublicHTTP,CANDLE,TOKENS


def fresh(books,now,ask):
    result=deepcopy(books)
    for side in result:
        result[side].update(timestamp=str(int(now.timestamp()*1000)),_received_at_utc=now.isoformat())
    result['Up'].update(asks=[{'price':str(ask),'size':'10000'}],bids=[{'price':str(ask-.01),'size':'10000'}])
    return result


def ledger(tmp_path):
    f,m,b,n=inputs(p_ml=.6)
    return DirectionLedger(tmp_path/'lab.db',activated_at=n-timedelta(seconds=3)),f,m,b,n


def test_immediate_follows_majority_even_when_edge_negative_without_artificial_delay(tmp_path):
    l,f,m,b,n=ledger(tmp_path)
    n=__import__('datetime').datetime.fromisoformat(f['recorded_at'])+timedelta(milliseconds=100)
    decisions=l.process_forecast(f,m,fresh(b,n,.8),n)
    immediate=decisions[0]
    assert immediate['status']=='filled' and immediate['selected_outcome']=='Up'
    assert immediate['net_edge']<0
    assert all(d['status']=='pending' for d in decisions[1:])
    assert len(l.snapshot()['accounts'])==3
    assert l.snapshot()['accounts'][0]['account_group']=='direction_3m'


def test_down_signal_never_buys_a_cheap_up_contract_and_confirmed_settlement_pays_once(tmp_path):
    l,f,m,b,n=ledger(tmp_path);f['p_up']=.3
    b['Up'].update(asks=[{'price':'.10','size':'10000'}],bids=[{'price':'.09','size':'10000'}])
    b['Down'].update(asks=[{'price':'.70','size':'10000'}],bids=[{'price':'.69','size':'10000'}])
    decisions=l.process_forecast(f,m,b,n)
    assert decisions[0]['selected_outcome']=='Down' and decisions[0]['status']=='filled'
    assert all(d['status']=='pending' and d['selected_outcome']=='Down' for d in decisions[1:])
    m.update(closed=True,umaResolutionStatus='resolved',tokens=[{'token_id':json.loads(m['clobTokenIds'])[0],'outcome':'Up','winner':False},{'token_id':json.loads(m['clobTokenIds'])[1],'outcome':'Down','winner':True}])
    assert l.settle_market(m,n+timedelta(minutes=15))==1
    assert l.settle_market(m,n+timedelta(minutes=16))==0
    assert l.snapshot()['positions'][0]['realized_pnl']>0


def test_50_and_40_watchers_wait_and_fill_frozen_side_within_same_original_contract(tmp_path):
    l,f,m,b,n=ledger(tmp_path)
    assert [x['status'] for x in l.process_forecast(f,m,fresh(b,n,.7),n)]==['filled','pending','pending']
    later=n+timedelta(minutes=2)
    decisions=l.process_forecast(f,m,fresh(b,later,.5),later)
    assert [x['status'] for x in decisions]==['filled','filled','pending']
    assert decisions[0]['duplicate']
    assert decisions[1]['p_up']==.6 and decisions[1]['selected_outcome']=='Up'
    later+=timedelta(minutes=2)
    assert [x['status'] for x in l.process_forecast(f,m,fresh(b,later,.4),later)]==['filled','filled','filled']
    state=l.snapshot()
    assert len(state['positions'])==3
    assert all(p['outcome']=='Up' and p['cost']+p['fee']<=100.000001 for p in state['positions'])
    assert next(p for p in state['positions'] if p['account_id'].endswith('_50'))['details']['details']['fill']['fills'][0]['price']=='0.5'
    assert next(p for p in state['positions'] if p['account_id'].endswith('_40'))['details']['details']['fill']['fills'][0]['price']=='0.4'
    assert len({p['condition_id'] for p in state['positions']})==1


def test_last_trade_bid_or_partial_depth_does_not_count_as_limit_fill(tmp_path):
    l,f,m,b,n=ledger(tmp_path);books=fresh(b,n,.7)
    books['Up']['last_trade_price']='.40';books['Up']['bids']=[{'price':'.40','size':'1000'}]
    assert all(d['status']=='pending' for d in l.process_forecast(f,m,books,n)[1:])
    later=n+timedelta(seconds=2);books=fresh(b,later,.49)
    books['Up']['asks']=[{'price':'.49','size':'5'},{'price':'.51','size':'10000'}]
    assert l.process_forecast(f,m,books,later)[1]['reason']=='INSUFFICIENT_FOK_DEPTH'
    assert len(l.snapshot()['positions'])==1


def test_direction_accounts_never_process_5m_or_pre_activation_forecasts(tmp_path):
    l,f,m,b,n=ledger(tmp_path)
    f['checkpoint']=5
    assert l.process_forecast(f,m,b,n)==[]
    f['checkpoint']=3
    l2=DirectionLedger(tmp_path/'new.db',activated_at=n+timedelta(seconds=1))
    assert l2.process_forecast(f,m,b,n)==[]
    assert l2.snapshot()['positions']==[]


def test_restart_keeps_waiting_signal_after_twenty_seconds_and_does_not_reset_cash(tmp_path):
    l,f,m,b,n=ledger(tmp_path);l.process_forecast(f,m,fresh(b,n,.7),n)
    activation=l.activated_at;l.close()
    later=n+timedelta(minutes=5)
    l=DirectionLedger(tmp_path/'lab.db',activated_at=later)
    assert l.activated_at==activation
    assert len(l.pending_signals())==2
    assert l.snapshot('ml_3m_immediate')['accounts'][0]['cash']<10000
    l.process_forecast(f,m,fresh(b,later,.4),later)
    assert len(l.snapshot()['positions'])==3


def test_pause_cancels_waiting_signal_and_resume_does_not_backfill(tmp_path):
    l,f,m,b,n=ledger(tmp_path);l.process_forecast(f,m,fresh(b,n,.7),n)
    l.set_enabled(False);later=n+timedelta(seconds=3)
    results=l.process_forecast(f,m,fresh(b,later,.4),later)
    assert [r['reason'] for r in results[1:]]==['PAPER_PAUSED','PAPER_PAUSED']
    l.set_enabled(True);l.process_forecast(f,m,fresh(b,later,.4),later)
    assert len(l.snapshot()['positions'])==1


class LimitHTTP(PublicHTTP):
    ask=.7
    def handle(self,request):
        response=super().handle(request)
        if request.url.path=='/book' and request.url.params['token_id']==TOKENS['Up']:
            value=response.json();value.update(asks=[{'price':str(self.ask),'size':'10000'}],
                                                bids=[{'price':str(round(self.ask-.01,2)),'size':'10000'}])
            return httpx.Response(200,json=value)
        return response


@pytest.fixture
def direction_worker(tmp_path):
    clock=Clock();clock.value=CANDLE+timedelta(minutes=3,milliseconds=100)
    bridge=Bridge(clock)
    bridge.forecast.update(checkpoint=3,source_time=(CANDLE+timedelta(minutes=3)).isoformat(),
                           recorded_at=(CANDLE+timedelta(minutes=3,milliseconds=200)).isoformat(),p_up=.7)
    http=LimitHTTP(clock)
    service=DirectionExperiments(tmp_path,{},bridge,client=http.client,clock=clock)
    clock.value+=timedelta(milliseconds=200)
    yield service,clock,http,bridge
    asyncio.run(service.close());asyncio.run(http.client.aclose())


def test_service_frozen_3m_direction_survives_new_5m_prediction(direction_worker):
    service,clock,http,bridge=direction_worker
    asyncio.run(service.poll_once())
    assert len(service.snapshot()['positions'])==1
    bridge.forecast.update(checkpoint=5,source_time=(CANDLE+timedelta(minutes=5)).isoformat(),p_up=.1)
    clock.value=CANDLE+timedelta(minutes=5,seconds=1);http.ask=.4
    asyncio.run(service.poll_once())
    positions=service.snapshot()['positions']
    assert len(positions)==3 and all(p['outcome']=='Up' for p in positions)
    assert all(p['details']['p_up']==.7 for p in positions)
    assert all(request.method=='GET' for request in http.requests)


def test_service_expires_waiters_without_buying_at_or_after_cutoff(direction_worker):
    service,clock,http,bridge=direction_worker
    asyncio.run(service.poll_once());clock.value=CANDLE+timedelta(minutes=14,seconds=45);http.ask=.4
    asyncio.run(service.poll_once())
    state=service.snapshot()
    assert len(state['positions'])==1 and not state['pending_signals']
    assert sum(d['reason']=='SIGNAL_EXPIRED' for d in state['decisions'])==2


def test_restart_expires_waiters_at_same_candle_deadline(tmp_path):
    l,f,m,b,n=ledger(tmp_path);l.process_forecast(f,m,fresh(b,n,.7),n);l.close()
    deadline=__import__('datetime').datetime.fromisoformat(f['candle_time'])+timedelta(minutes=14,seconds=45)
    l=DirectionLedger(tmp_path/'lab.db',activated_at=deadline)
    assert not l.pending_signals()
    assert sum(d['reason']=='SIGNAL_EXPIRED' for d in l.snapshot()['decisions'])==2


def test_service_does_not_activate_stale_or_preexisting_signals(direction_worker):
    service,clock,http,bridge=direction_worker
    bridge.forecast['recorded_at']=(service.ledger.activated_at-timedelta(seconds=1)).isoformat()
    asyncio.run(service.poll_once());assert not http.requests and not service.snapshot()['decisions']
    bridge.forecast['recorded_at']=(CANDLE+timedelta(minutes=3,milliseconds=200)).isoformat()
    clock.value+=timedelta(seconds=30)
    asyncio.run(service.poll_once());assert not http.requests


def test_suite_baseline_money_and_histories_are_separate_and_pause_covers_both(tmp_path):
    f,m,b,n=inputs();base=PaperLedger(tmp_path/'data/normalized/m4_7/paper.sqlite3')
    base.process_forecast(f,m,b,n);before=base.snapshot();base.close()
    (tmp_path/'config').mkdir();(tmp_path/'config/m4_7_experiments.json').write_text('{}')
    clock=Clock();suite=PaperSuite(tmp_path,{},Bridge(clock))
    try:
        result=suite.snapshot()
        assert len(result['accounts'])==9 and len(result['positions'])==len(before['positions'])
        for account in before['accounts']:
            actual=next(x for x in result['accounts'] if x['id']==account['id'])
            assert actual['cash']==account['cash'] and actual['total_trades']==account['total_trades']
        assert all(a['cash']==10000 for a in result['accounts'] if a['id'] in STRATEGIES)
        suite.set_enabled(False)
        assert not suite.baseline.enabled and not suite.experiments.enabled
        suite.set_enabled(True)
        assert suite.snapshot('ml_3m_pullback_40')['accounts'][0]['cash']==10000
    finally:
        asyncio.run(suite.close())


def test_forward_curve_uses_complete_fee_inclusive_settlements_in_recorded_time_order(tmp_path):
    l,f,m,b,n=ledger(tmp_path)
    def resolve(market,winner,when):
        market=deepcopy(market)
        market.update(closed=True,umaResolutionStatus='resolved',tokens=[
            {'token_id':token,'outcome':side,'winner':side==winner}
            for side,token in zip(('Up','Down'),json.loads(market['clobTokenIds']))])
        assert l.settle_market(market,when)==3
    l.process_forecast(f,m,fresh(b,n,.4),n)
    # Resolution delays can reverse the order in which contracts settle.
    resolve(m,'Up',n+timedelta(minutes=40))
    f2,m2,b2,n2=inputs(offset=1,p_ml=.6)
    l.process_forecast(f2,m2,fresh(b2,n2,.4),n2)
    resolve(m2,'Down',n2+timedelta(minutes=15))
    f3,m3,b3,n3=inputs(offset=2,p_ml=.6)
    l.process_forecast(f3,m3,fresh(b3,n3,.4),n3)  # Open: excluded from realized P&L.
    changes=l.conn.total_changes
    value=l.snapshot(limit=1)
    assert l.conn.total_changes==changes and len(value['positions'])==1
    performance=value['realized_performance']
    assert performance['source']=='FORWARD_PAPER_LEDGER' and performance['complete']
    assert performance['basis']=='REALIZED_NET_PNL' and performance['fees_included']
    assert len(performance['accounts'])==3
    for curve in performance['accounts']:
        account=next(a for a in value['accounts'] if a['id']==curve['account_id'])
        assert curve['settled_trades']==account['settled_positions']==2
        assert account['open_positions']==1
        assert curve['realized_pnl']==pytest.approx(account['realized_pnl'])
        assert len(curve['points'])==3 and curve['points'][0]['cumulative_pnl']==0
        assert curve['points'][1]['timestamp']==(n2+timedelta(minutes=15)).isoformat()
        assert curve['points'][1]['cumulative_pnl']==pytest.approx(-100)
        assert curve['points'][-1]['timestamp']==(n+timedelta(minutes=40)).isoformat()
    one=l.snapshot('ml_3m_pullback_50',limit=1)['realized_performance']
    assert len(one['accounts'])==1 and one['accounts'][0]['settled_trades']==2
    l.close()


def test_fresh_forward_accounts_have_complete_zero_curves_without_invented_settlements(tmp_path):
    l,_,_,_,_=ledger(tmp_path)
    performance=l.snapshot()['realized_performance']
    for account in performance['accounts']:
        assert account['realized_pnl']==0 and account['settled_trades']==0
        assert account['points']==[{'timestamp':l.activated_at.isoformat(),'cumulative_pnl':0.0,'settled_trades':0}]
    l.close()
