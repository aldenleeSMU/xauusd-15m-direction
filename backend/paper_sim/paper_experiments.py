"""Forward-only 3m direction experiments; public snapshot taker simulation only.

The original six accounts and their policies stay in paper.sqlite3. This suite
uses a separate ledger. A cap is tested against executable asks, not last trade,
midpoint, bid touches or an assumed resting-order queue fill.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
import time

from .paper import PaperService, timestamp, outcome_tokens, UTC
from .paper_core import PaperLedger, _iso, _json

STRATEGIES = {
    'ml_3m_immediate': {'mode':'immediate','label':'3m · Immediate','limit_price':None},
    'ml_3m_pullback_50': {'mode':'pullback','label':'3m · Buy at ≤50¢','limit_price':.50},
    'ml_3m_pullback_40': {'mode':'pullback','label':'3m · Buy at ≤40¢','limit_price':.40},
}
EXPERIMENT_DEFAULTS = {'enabled':True,'initial_balance':10000,'stake':100,'max_allocated':500,
    'min_edge':.03,'simulated_delay_seconds':0,'max_forecast_age_seconds':20,
    'min_remaining_seconds':15,'max_book_age_seconds':3}


class DirectionLedger(PaperLedger):
    def __init__(self, path, config=None, *, activated_at=None):
        super().__init__(path,EXPERIMENT_DEFAULTS | (config or {}),
                         account_specs=[(key,'ml',3) for key in STRATEGIES],startup_time=activated_at)
        with self._atomic():
            self.conn.execute("INSERT OR IGNORE INTO settings VALUES('activated_at',?)",
                              (_iso(activated_at or datetime.now(UTC)),))
            self.activated_at=timestamp(self.conn.execute("SELECT value FROM settings WHERE key='activated_at'").fetchone()[0])

    def process_forecast(self,forecast,market,books,now):
        if forecast.get('checkpoint') != 3:
            return []
        if timestamp(forecast['recorded_at']) < self.activated_at:
            return []
        return [self._process_one(key,'ml',forecast,market,books,timestamp(now),strategy=strategy)
                for key,strategy in STRATEGIES.items()]

    def _account_state(self,account,now=None,*,db=None):
        value=super()._account_state(account,now,db=db)
        spec=STRATEGIES[account['id']]
        return value | {'label':spec['label'],'account_group':'direction_3m',
                        'comparison_order':list(STRATEGIES).index(account['id']),
                        'strategy':spec['mode'],'limit_price':spec['limit_price'],
                        'direction_only':True,'edge_filter_enabled':False,
                        'activated_at':_iso(self.activated_at)}

    def pending_signals(self):
        with self._read_snapshot() as db:
            return [json.loads(row[0]) for row in db.execute(
                "SELECT payload FROM decisions WHERE status='pending' ORDER BY id")]

    def _snapshot(self,db,account_id,limit):
        # Read the complete settlement curve from the same committed snapshot as the totals.
        value=super()._snapshot(db,account_id,limit)
        accounts={a['id']:{'account_id':a['id'],'label':a['label'],
            'settled_trades':0,'realized_pnl':0.0,
            'points':[{'timestamp':_iso(self.activated_at),'cumulative_pnl':0.0,'settled_trades':0}]}
            for a in value['accounts']}
        totals={key:Decimal(0) for key in accounts}
        for row in db.execute("SELECT account_id,settled_at,realized_pnl FROM positions "
                "WHERE status='settled' AND settled_at IS NOT NULL AND realized_pnl IS NOT NULL "
                "ORDER BY settled_at,id"):
            key=row['account_id']
            if key not in accounts:
                continue
            item=accounts[key];totals[key]+=Decimal(row['realized_pnl'])
            item['settled_trades']+=1;item['realized_pnl']=float(totals[key])
            point={'timestamp':row['settled_at'],'cumulative_pnl':float(totals[key]),
                   'settled_trades':item['settled_trades']}
            if item['points'][-1]['timestamp']==row['settled_at']:
                item['points'][-1]=point
            else:
                item['points'].append(point)
        value['realized_performance']={'source':'FORWARD_PAPER_LEDGER','basis':'REALIZED_NET_PNL',
            'complete':True,'fees_included':True,'activated_at':_iso(self.activated_at),
            'asof':_iso(datetime.now(UTC)),'accounts':list(accounts.values())}
        return value


class DirectionExperiments(PaperService):
    def __init__(self,root,config,direction_bridge,*,client=None,clock=None):
        policy=EXPERIMENT_DEFAULTS.copy()
        path=Path(root)/'config/m4_7_experiments.json'
        if path.exists():
            loaded=json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(loaded,dict):
                raise ValueError('Direction experiment policy must be an object')
            policy.update({key:loaded[key] for key in policy if key in loaded})
        # These experiments intentionally remove the artificial waiting period.
        # Request/response and prediction publication still have real latency.
        policy['simulated_delay_seconds']=0
        now=timestamp(clock()) if clock else datetime.now(UTC)
        ledger=DirectionLedger(Path(root)/'data/normalized/m4_7/direction_experiments.sqlite3',
                               policy,activated_at=now)
        super().__init__(root,{},direction_bridge,ledger=ledger,client=client,clock=clock)
        self.policy=policy
        self._active={}
        for item in ledger.pending_signals():
            forecast=item['details']['forecast'].copy()
            forecast.pop('_service_skip_reason',None)
            forecast.pop('_service_error',None)
            self._active[self._key(forecast)]=forecast
        self.reason='Waiting for the next newly published LightGBM 3m prediction'

    @staticmethod
    def _key(forecast):
        return (forecast.get('mode'),forecast.get('bundle_digest'),forecast.get('candle_time'),
                forecast.get('checkpoint'),forecast.get('source_time'))

    async def poll_once(self):
        started=time.perf_counter()
        self.last_poll={'started_at':timestamp(self._clock()).isoformat(),'finished_at':None,'duration_seconds':None}
        try:
            now=timestamp(self._clock())
            for key,forecast in list(self._active.items()):
                if now >= timestamp(forecast['candle_time'])+timedelta(minutes=15)-timedelta(seconds=self.policy['min_remaining_seconds']):
                    self._record(forecast,self._pending_evidence.get(key,{}),{},now,'SIGNAL_EXPIRED')
                    self._remember(key);self._active.pop(key);self._pending_evidence.pop(key,None)
            state=await asyncio.wait_for(self.direction.snapshot(),timeout=4)
            now=timestamp(self._clock())
            self.mode=state.get('mode','unavailable')
            gate=self._state_gate(state,now)
            self.status='PAUSED' if not self.enabled else 'DATA_UNAVAILABLE' if gate else 'READY'
            self.reason='Entries paused; positions continue marking and settling' if not self.enabled else gate or 'Following the frozen 3m direction; no minimum-edge filter'
            if gate:
                return
            candidates=[state.get('latest')]+[item.get('forecast') for item in state.get('timeline',[]) if isinstance(item,dict)]
            for forecast in candidates:
                if not isinstance(forecast,dict) or forecast.get('checkpoint')!=3:
                    continue
                key=self._key(forecast)
                if key in self._seen or key in self._active:
                    continue
                try:
                    source,recorded,candle=(timestamp(forecast[name]) for name in ('source_time','recorded_at','candle_time'))
                    if recorded < self.ledger.activated_at or not 0 <= (now-source).total_seconds() <= self.policy['max_forecast_age_seconds']:
                        continue
                    if source != candle+timedelta(minutes=3) or candle != timestamp((state.get('candle') or {})['time']):
                        continue
                    if forecast.get('mode')!='live' or forecast.get('quality')!='OK':
                        continue
                    if forecast.get('bundle_digest')!=(state.get('model') or {}).get('digest') or forecast.get('model_version')!=(state.get('model') or {}).get('version'):
                        continue
                except (KeyError,ValueError,TypeError):
                    continue
                self._active[key]=forecast.copy()
            for key,forecast in list(self._active.items()):
                market=self._pending_evidence.get(key,{})
                reason=None if self.enabled else 'PAPER_PAUSED'
                if forecast.get('bundle_digest')!=(state.get('model') or {}).get('digest'):
                    reason='FORECAST_MODEL_IDENTITY_MISMATCH'
                if timestamp(forecast['candle_time']) != timestamp((state.get('candle') or {})['time']):
                    reason='SIGNAL_EXPIRED'
                books={};error=None
                if not reason:
                    try:
                        if not market:
                            market=await self._market(timestamp(forecast['candle_time']))
                        # The same fresh executable snapshot is independently
                        # evaluated by each counterfactual account.
                        tokens=outcome_tokens(market)
                        side='Up' if float(forecast['p_up'])>=.5 else 'Down'
                        books=await self._books({side:tokens[side]})
                    except Exception as exc:
                        reason='PUBLIC_DATA_UNAVAILABLE';error=f'{type(exc).__name__}: {exc}'
                now=timestamp(self._clock())
                if not self.enabled:
                    reason='PAPER_PAUSED'
                decisions=self._record(forecast,market,books,now,reason,error)
                self._pending_evidence[key]=market
                if decisions and all(item.get('status')!='pending' for item in decisions):
                    self._remember(key);self._active.pop(key,None);self._pending_evidence.pop(key,None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.status='DATA_UNAVAILABLE';self.reason=f'Direction comparison unavailable: {type(exc).__name__}: {exc}'
        finally:
            self.last_poll.update(finished_at=timestamp(self._clock()).isoformat(),duration_seconds=time.perf_counter()-started)

    async def run(self):
        if self._closed or self._running:
            return
        self._running=True
        self._tasks=[asyncio.create_task(self._loop(self.poll_once,.25)),
                     asyncio.create_task(self._loop(self.settle_once,15)),
                     asyncio.create_task(self._loop(self.mark_once,2))]
        try:
            await asyncio.gather(*self._tasks)
        finally:
            for task in self._tasks:
                task.cancel()
            await asyncio.gather(*self._tasks,return_exceptions=True)
            self._running=False

    def snapshot(self,account_id=None,limit=100):
        value=super().snapshot(account_id,limit)
        value['realized_performance']['asof']=value['asof']
        value['policy'].update(checkpoints=[3],models=['lightgbm'],min_edge=None,
             edge_filter_enabled=False,direction_only=True,price_limits=[None,.5,.4],poll_interval_seconds=.25)
        value['risk']['min_edge']=None
        value['pending_signals']=[{key:item.get(key) for key in ('account_id','selected_outcome','limit_price','source_time','candle_time','observed_best_ask','reason','updated_at')}
                                  for item in self.ledger.pending_signals()]
        # Retain full raw evidence in SQLite; the UI needs only a small summary.
        for item in value['decisions']:
            item['details']={key:val for key,val in item.get('details',{}).items() if key not in ('books','market','forecast','validated_book')}
        for item in value['positions']+value['trades']:
            item['id']='direction:'+str(item['id'])
            if 'position_id' in item:
                item['position_id']='direction:'+str(item['position_id'])
            detail=item.get('details',{})
            if 'details' in detail:
                detail['details']={key:val for key,val in detail['details'].items() if key not in ('books','market','forecast','validated_book')}
            detail.pop('confirmed_venue_resolution',None)
        return value


class PaperSuite:
    """One read/control surface; baseline and direction ledgers remain isolated."""
    def __init__(self,root,config,direction):
        self.baseline=PaperService(root,config,direction)
        self.experiment_error=None
        try:
            self.experiments=DirectionExperiments(root,config,direction)
            if not self.baseline.enabled:
                self.experiments.set_enabled(False)
        except Exception as exc:
            self.experiments=None
            self.experiment_error=f'{type(exc).__name__}: {exc}'

    async def run(self):
        await asyncio.gather(self.baseline.run(),*([self.experiments.run()] if self.experiments else []))

    async def close(self):
        await asyncio.gather(self.baseline.close(),*([self.experiments.close()] if self.experiments else []))

    def snapshot(self,account_id=None,limit=100):
        if account_id in STRATEGIES:
            if not self.experiments:
                raise ValueError('Direction experiments unavailable')
            return self.experiments.snapshot(account_id,limit)
        if account_id:
            return self.baseline.snapshot(account_id,limit)
        original=self.baseline.snapshot(limit=limit)
        if not self.experiments:
            original['experiment_error']=self.experiment_error
            return original
        extra=self.experiments.snapshot(limit=limit)
        for account in original['accounts']:
            account['account_group']='baseline';account['strategy']='best_net_edge'
        for key in ('accounts','positions','trades','decisions','equity_curve'):
            original[key]+=extra[key]
        original['experiments']={key:extra.get(key) for key in ('status','enabled','reason','policy','pending_signals','maintenance','last_poll','realized_performance')}
        original['groups']=[{'id':'baseline','label':'Original 6 · Edge filter'},{'id':'direction_3m','label':'3m direction lab · New'}]
        original['enabled']=self.baseline.enabled and self.experiments.enabled
        return original

    def set_enabled(self,enabled):
        previous=self.baseline.enabled
        self.baseline.set_enabled(enabled)
        try:
            if self.experiments:
                self.experiments.set_enabled(enabled)
        except Exception:
            self.baseline.set_enabled(previous)
            raise
        return self.snapshot()


def create_paper_service(root,config,direction):
    if (Path(root)/'config/m4_7_experiments.json').exists():
        return PaperSuite(root,config,direction)
    return PaperService(root,config,direction)
