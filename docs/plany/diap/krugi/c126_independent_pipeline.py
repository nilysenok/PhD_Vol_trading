"""Own direct-date C126 signals, frozen own116 orders and independent107 money."""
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
from c116_independent_execution import execute,ORDERS
from c118_independent_source import crossings,evening,CROSSINGS,EVENING,EVENT
from c126_independent_data import prepare,daily
from c126_independent_source import generate
CENTRES=tuple(f'C126:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROL_IDS=tuple('C126:CTRL-'+s for s in ('S5','S6'))
DIAGNOSTICS=tuple(f'C126:{p}-{s}' for p in ('REF118','AGE','SELL','LAG','PRICEUP','PRICEDOWN','OLDUP','OLDDOWN','OLDLAG') for s in ('S5','S6'))
ALL_IDS=CONTROL_IDS+DIAGNOSTICS+CENTRES


def definition(name):
    require(name in CENTRES+DIAGNOSTICS,'Unknown C126 policy')
    if name in CENTRES:return name[5:7],int(name[-1]),'CENTRE'
    mode=name[5:-3];kind=dict(REF118=0,AGE=1,SELL=2,LAG=3,PRICEUP=1,PRICEDOWN=2,OLDUP=1,OLDDOWN=2,OLDLAG=3)[mode]
    return name[-2:],kind,mode


class SourceCache:
    def __init__(self):self.key=None;self.raw={};self.error=None;self.contexts={};self.prepared={};self.generated={};self.streams={};self.sums={}

    def source(self,market,name,offset):
        key=digest({k:v for k,v in market.items() if k!='klyuch'})
        if self.key is not None and key!=self.key:raise ValueError('Changed C126 cached inputs')
        if self.key is None:
            self.raw,self.error=normalize(market['bary']);self.contexts=contexts(self.raw,self.error);self.prepared=prepare(self.contexts);self.key=key
        if (name,offset) not in self.generated:
            strategy,kind,mode=definition(name)
            if strategy not in self.streams:
                self.streams[strategy]=crossings(self.contexts,strategy,0);self.sums[strategy]=daily(self.prepared,self.streams[strategy])
            stream=self.streams[strategy]
            if kind==0:value=evening(self.contexts,stream,'C118:'+strategy+'-1',0,self.error)
            else:value=generate(self.prepared,self.sums[strategy],stream,name,strategy,kind,mode,offset,self.error)
            self.generated[name,offset]=value
        return self.generated[name,offset]


def central_result(market,name,*,cache=None,years=None,offset=0):
    partial={k:pd.DataFrame(columns=c) for k,c in [('evening',EVENING),('events',EVENT),('decisions',DECISIONS),('orders',ORDERS),('ledger',LEDGER)]}
    try:
        strategy,kind,mode=definition(name);require(type(offset) is int and offset in (-1,0,1) and (name in CENTRES or offset==0),'Invalid offset')
        partial['crossings']=pd.DataFrame(columns=CROSSINGS)
        require('dni' in market and len(market['dni'])>0,'Missing calendar');dates=pd.DatetimeIndex(market['dni'])
        expected=pd.DatetimeIndex(sorted({d for b in market['bary'].values() for d in pd.to_datetime(b.vremya).dt.normalize()}))
        require(dates.equals(expected),'Financial calendar differs from raw union')
        selected=sorted({d.year for d in dates if d.year>=2015}) if years is None else list(years)
        require(all(type(y) is int for y in selected) and len(set(selected))==len(selected) and set(selected)=={d.year for d in dates if d.year>=2015},'Bad policy years')
        market=prepare_market_boundary(market);cache=SourceCache() if cache is None else cache
        generated=cache.source(market,name,offset);partial.update({k:v.copy(deep=True) for k,v in generated.items()})
        horizon=cache.error[0] if cache.error is not None else max(b.vremya.max() for b in cache.raw.values() if len(b))+pd.Timedelta(minutes=10)
        positions,decisions,ledger,orders=execute(cache,generated,horizon);partial.update(decisions=decisions,ledger=ledger,orders=orders)
        if cache.error is not None:raise ValueError('C126 raw DOMAIN_ERROR '+str(cache.error))
        money=assemble(market,positions);money.update(partial,**context_tables(cache));money['source_calendar']=pd.DataFrame(dict(date=dates))
        raw={t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
        view=dict(tables=money,market=market,metadata=dict(policy_id=name,offset=offset,policy_years=selected,
            input_arrays=input_proof(market),input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
        rate_evidence(view);return dict(views={'primary':view})
    except BaseException as e:e.c126_partial=partial;raise


def callbacks(full,standard,original,descriptors):
    cache=SourceCache();result={n:lambda s=n[-2:]:control_result(full,standard,original,descriptors[s]) for n in CONTROL_IDS}
    result.update({n:lambda n=n:central_result(full,n,cache=cache) for n in DIAGNOSTICS+CENTRES})
    return result
