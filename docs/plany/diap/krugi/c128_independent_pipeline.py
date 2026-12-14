"""Independent C128 decisions and orders with own frozen linear money book."""
import pandas as pd
from c102_provenance import digest
from c107_book import prepare_market_boundary
from c107_independent_book import assemble,score_result
from c109_independent_controls import control_result
from c109_inputs import input_proof
from c106_book import rate_evidence,input_inventory
from c112_independent_book import context_tables,SOURCE_FIELDS
from c114_independent_source import normalize,contexts,require
from c114_independent_pipeline import DECISIONS,LEDGER
from c116_independent_execution import ORDERS
from c118_independent_source import crossings,evening,CROSSINGS,EVENING,EVENT
from c128_independent_day import prepare,generate
from c128_independent_prior import AUDIT,PRIOR,prior,pair_index
from c128_independent_actor import execute
CONTROL_IDS=('C128:CTRL-S5','C128:CTRL-S6')
DIAGNOSTICS=tuple('C128:'+s for s in ('REF118-S5','REF118-S6','LOSS-S5','REVERSE-S5','NEUTRAL-S5','ALL-S6','BROAD-S6'))
CENTRES=('C128:S5-1','C128:S5-2','C128:S6-1')
ALL_IDS=CONTROL_IDS+DIAGNOSTICS+CENTRES
PAIRS=('C128:S5-2','C128:REVERSE-S5','C128:NEUTRAL-S5')


def definition(name):
    require(name in DIAGNOSTICS+CENTRES,'Unknown C128 policy')
    return 'S6' if name.endswith('S6') or ':S6-' in name else 'S5'


class SourceCache:
    def __init__(self):
        self.key=None;self.raw={};self.error=None;self.contexts={};self.day={};self.streams={};self.prior=None;self.history={};self.ref_years=None

    def source(self,market,name,offset,horizon=None):
        key=digest({k:v for k,v in market.items() if k!='klyuch'})
        require(self.key is None or self.key==key,'Changed C128 cached inputs')
        if self.key is None:
            self.raw,self.error=normalize(market['bary']);self.contexts=contexts(self.raw,self.error);self.day=prepare(self.contexts);self.key=key
        strategy=definition(name);shift=offset if strategy=='S5' else 0;token=(strategy,shift)
        if token not in self.streams:self.streams[token]=crossings(self.contexts,strategy,shift)
        out=evening(self.contexts,self.streams[token],'C118:'+strategy+'-1',shift,self.error)
        out['audit']=pd.DataFrame(columns=AUDIT)
        if name in ('C128:ALL-S6','C128:BROAD-S6','C128:S6-1'):
            day_events,out['audit'],out['_first']=generate(self.day,name,offset,horizon,self.error)
            pieces=[f for f in (out['events'],day_events) if len(f)]
            out['events']=(pd.concat(pieces,ignore_index=True) if pieces else out['events']).sort_values(['ticker','bar']).reset_index(drop=True)
        return out


def calendar(market,years):
    require('dni' in market and len(market['dni'])>0,'Missing calendar');dates=pd.DatetimeIndex(market['dni'])
    expected=pd.DatetimeIndex(sorted({d for b in market['bary'].values() for d in pd.to_datetime(b.vremya).dt.normalize()}))
    require(dates.equals(expected),'Financial calendar differs from raw union')
    selected=sorted({d.year for d in dates if d.year>=2015}) if years is None else list(years)
    require(all(type(y) is int for y in selected) and len(set(selected))==len(selected) and set(selected)=={d.year for d in dates if d.year>=2015},'Bad policy years')
    return dates,selected


def central_result(market,name,*,cache=None,years=None,offset=0):
    partial={k:pd.DataFrame(columns=c) for k,c in [('crossings',CROSSINGS),('evening',EVENING),('events',EVENT),('audit',AUDIT),('decisions',DECISIONS),('orders',ORDERS),('ledger',LEDGER)]}
    try:
        strategy=definition(name);require(type(offset) is int and offset in (-1,0,1) and (name in CENTRES or offset==0),'Invalid offset')
        cache=SourceCache() if cache is None else cache
        require(name not in PAIRS or cache.prior is not None,'Missing completed REF118-S5; implicit execution prohibited')
        dates,selected=calendar(market,years);market=prepare_market_boundary(market)
        require(name not in PAIRS or cache.ref_years==selected,'REF policy years mismatch')
        horizon=max(b.vremya.max() for b in market['bary'].values() if len(b))+pd.Timedelta(minutes=10)
        source=cache.source(market,name,offset,horizon)
        if cache.error is not None:
            horizon=cache.error[0]
            if name in ('C128:ALL-S6','C128:BROAD-S6','C128:S6-1'):source=cache.source(market,name,offset,horizon)
        partial.update({k:v.copy(deep=True) for k,v in source.items() if not k.startswith('_')})
        positions,tables=execute(cache,source,name,horizon,cache.history);partial.update(tables)
        if name.startswith('C128:REF118-'):partial.pop('audit',None)
        for k in ('events','decisions','orders','ledger','audit'):
            if k in partial:partial[k]=partial[k].sort_values(['ticker','bar'],kind='stable').reset_index(drop=True)
        if cache.error is not None:raise ValueError('C128 raw DOMAIN_ERROR '+str(cache.error))
        money=assemble(market,positions);money.update(partial,**context_tables(cache));money['source_calendar']=pd.DataFrame(dict(date=dates))
        if name=='C128:REF118-S5':
            value=prior(market,money);money['prior']=value;cache.prior=value.copy(deep=True);cache.history=pair_index(value);cache.ref_years=list(selected)
        raw={t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
        view=dict(tables=money,market=market,metadata=dict(policy_id=name,offset=offset,policy_years=selected,input_arrays=input_proof(market),input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
        rate_evidence(view);return dict(views={'primary':view})
    except BaseException as e:e.c128_partial=partial;raise


def callbacks(full,standard,original,descriptors):
    cache=SourceCache();result={n:lambda s=n[-2:]:control_result(full,standard,original,descriptors[s]) for n in CONTROL_IDS}
    result.update({n:lambda n=n:central_result(full,n,cache=cache) for n in DIAGNOSTICS+CENTRES});return result
