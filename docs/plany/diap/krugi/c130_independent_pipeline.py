"""Independent C130 aggregates, own frozen cap-only actor and linear money book."""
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
from c116_independent_execution import execute as reference_execute,ORDERS
from c118_independent_source import crossings,evening,CROSSINGS,EVENING,EVENT
from c128_independent_actor import execute
from c130_independent_data import prepare,day_rows
from c130_independent_source import pivots,daytime,AUDIT
CENTRES=('C130:S5-1','C130:S6-1','C130:S6-2')
CONTROL_IDS=('C130:CTRL-S5','C130:CTRL-S6')
DIAGNOSTICS=tuple('C130:'+s for s in ('REF118-S5','REF118-S6','HOME-S5','PRICE-S5','SIZE-S5','TOTAL-S5','UP-S6','ORDER-S6','BIG-S6','COUNT-S6','DISCOUNT-S6','MAJ-S6'))
ALL_IDS=CONTROL_IDS+DIAGNOSTICS+CENTRES


def definition(name):
    require(name in DIAGNOSTICS+CENTRES,'Unknown C130 policy');return 'S5' if name.endswith('S5') or ':S5-' in name else 'S6'


class SourceCache:
    def __init__(self):self.key=None;self.raw={};self.error=None;self.contexts={};self.features={};self.day={};self.streams={};self.rows={}

    def source(self,market,name,offset):
        key=digest({k:v for k,v in market.items() if k!='klyuch'});require(self.key is None or self.key==key,'Changed C130 cached inputs')
        if self.key is None:
            self.raw,self.error=normalize(market['bary']);self.contexts=contexts(self.raw,self.error);self.features=prepare(self.contexts);self.key=key
            self.day={t:dict(times=pd.DatetimeIndex([]),at={},cols={}) for t in self.raw}
        strategy=definition(name);ref=name.startswith('C130:REF118-')
        out=dict(crossings=pd.DataFrame(columns=CROSSINGS),evening=pd.DataFrame(columns=EVENING),events=pd.DataFrame(columns=EVENT))
        if ref or strategy=='S6':
            if strategy not in self.streams:self.streams[strategy]=crossings(self.contexts,strategy,0)
            out=evening(self.contexts,self.streams[strategy],'C118:'+strategy+'-1',0,self.error)
        if not ref:
            if strategy=='S5':audit,events=pivots(self.features,name,offset,self.error)
            else:
                if offset not in self.rows:self.rows[offset]=day_rows(self.features,780+10*offset)
                audit,events=daytime(self.features,name,offset,self.error,self.rows[offset])
            pieces=[f for f in (out['events'],events) if len(f)]
            out['events']=pd.concat(pieces,ignore_index=True) if pieces else out['events'];out['audit']=audit
            out['_first']={(r.ticker,pd.Timestamp(r.signal_date)):pd.Timestamp(r.signal_time) for r in events.itertuples() if r.reason=='day'}
        return out


def central_result(market,name,*,cache=None,years=None,offset=0):
    partial={k:pd.DataFrame(columns=c) for k,c in [('crossings',CROSSINGS),('evening',EVENING),('events',EVENT),('audit',AUDIT),('decisions',DECISIONS),('orders',ORDERS),('ledger',LEDGER)]}
    try:
        strategy=definition(name);require(type(offset) is int and offset in (-1,0,1) and (name in CENTRES or offset==0),'Invalid offset')
        require('dni' in market and len(market['dni'])>0,'Missing calendar');dates=pd.DatetimeIndex(market['dni'])
        expected=pd.DatetimeIndex(sorted({d for b in market['bary'].values() for d in pd.to_datetime(b.vremya).dt.normalize()}));require(dates.equals(expected),'Financial calendar differs from raw union')
        selected=sorted({d.year for d in dates if d.year>=2015}) if years is None else list(years)
        require(all(type(y) is int for y in selected) and len(set(selected))==len(selected) and set(selected)=={d.year for d in dates if d.year>=2015},'Bad policy years')
        market=prepare_market_boundary(market);cache=SourceCache() if cache is None else cache;source=cache.source(market,name,offset)
        partial.update({k:v.copy(deep=True) for k,v in source.items() if not k.startswith('_')})
        horizon=cache.error[0] if cache.error is not None else max(b.vremya.max() for b in cache.raw.values() if len(b))+pd.Timedelta(minutes=10)
        if name.startswith('C130:REF118-'):
            positions,decisions,ledger,orders=reference_execute(cache,source,horizon);partial.update(decisions=decisions,ledger=ledger,orders=orders);partial.pop('audit')
        else:positions,tables=execute(cache,source,name,horizon,{});partial.update(tables)
        for k in ('events','decisions','orders','ledger','audit'):
            if k in partial:partial[k]=partial[k].sort_values(['ticker','bar'],kind='stable').reset_index(drop=True)
        if cache.error is not None:raise ValueError('C130 raw DOMAIN_ERROR '+str(cache.error))
        tables=assemble(market,positions);tables.update(partial,**context_tables(cache));tables['source_calendar']=pd.DataFrame(dict(date=dates))
        raw={t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
        view=dict(tables=tables,market=market,metadata=dict(policy_id=name,offset=offset,policy_years=selected,input_arrays=input_proof(market),input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
        rate_evidence(view);return dict(views={'primary':view})
    except BaseException as e:e.c130_partial=partial;raise


def callbacks(full,standard,original,descriptors):
    cache=SourceCache();result={n:lambda s=n[-2:]:control_result(full,standard,original,descriptors[s]) for n in CONTROL_IDS}
    result.update({n:lambda n=n:central_result(full,n,cache=cache) for n in DIAGNOSTICS+CENTRES});return result
