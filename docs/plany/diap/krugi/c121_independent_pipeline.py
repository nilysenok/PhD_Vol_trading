"""Independent C121 sources, fractional execution and complete financial evidence."""
import pandas as pd
from c102_provenance import digest
from c107_book import prepare_market_boundary
from c109_independent_controls import control_result
from c109_inputs import input_proof
from c106_book import rate_evidence,input_inventory
from c112_independent_book import context_tables,SOURCE_FIELDS
from c112_independent_schema import frame
from c114_independent_source import normalize,contexts,require
from c115_independent_source import source_tables
from c121_independent_actor import simulate
from c121_independent_book import assemble,score_result
from c121_independent_state import DECISIONS,LEDGER,ACTIONS,MODES
CENTRES=tuple(f'C121:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROL_IDS=tuple('C121:CTRL-'+s for s in ('S5','S6'))
DIAGNOSTICS=tuple(f'C121:{p}-{s}' for p in ('B0','ROLL') for s in ('S5','S6'))
ALL_IDS=CONTROL_IDS+DIAGNOSTICS+CENTRES


class SourceCache:
    def __init__(self):self.key=None;self.raw={};self.error=None;self.contexts={};self.sources={}

    def source(self,market,strategy):
        key=digest({k:v for k,v in market.items() if k!='klyuch'})
        if self.key is not None and key!=self.key:raise ValueError('Changed C121 cached source')
        if self.key is None:
            self.raw,self.error=normalize(market['bary']);self.contexts=contexts(self.raw,self.error);self.key=key
        if strategy not in self.sources:self.sources[strategy]=source_tables(self.contexts,strategy)
        return self.sources[strategy]


def definition(name):
    require(name in CENTRES+DIAGNOSTICS,'Unknown C121 policy')
    return (name[5:7],('A','B','C')[int(name[-1])-1]) if name in CENTRES else (name[-2:],name.split(':')[1].split('-')[0])


def central_result(market,name,*,cache=None,years=None,offset=0):
    partial=dict(events=frame('events'),**{k:pd.DataFrame(columns=c) for k,c in (
        ('decisions',DECISIONS),('ledger',LEDGER),('actions',ACTIONS),('modes',MODES))})
    try:
        strategy,policy=definition(name);require(type(offset) is int and offset in (-1,0,1) and (name in CENTRES or offset==0),'Invalid offset')
        require('dni' in market and len(market['dni'])>0,'Missing calendar');dates=pd.DatetimeIndex(market['dni'])
        expected=pd.DatetimeIndex(sorted({d for b in market['bary'].values() for d in pd.to_datetime(b.vremya).dt.normalize()}))
        require(dates.equals(expected),'Financial calendar differs from raw union')
        selected=sorted({d.year for d in dates if d.year>=2015}) if years is None else list(years)
        require(all(type(y) is int for y in selected) and len(set(selected))==len(selected) and set(selected)=={d.year for d in dates if d.year>=2015},'Bad policy years')
        market=prepare_market_boundary(market);cache=SourceCache() if cache is None else cache
        events=cache.source(market,strategy);partial['events']=events.copy(deep=True)
        horizon=cache.error[0] if cache.error is not None else max(b.vremya.max() for b in cache.raw.values() if len(b))+pd.Timedelta(minutes=10)
        positions,tables=simulate(cache,events,policy,offset,horizon);partial.update(tables)
        if cache.error is not None:raise ValueError('C121 raw DOMAIN_ERROR '+str(cache.error))
        raw={t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())};views={}
        for view_name,scale in ([('primary',1.),('half',.5)] if policy=='B0' else [('primary',1.)]):
            evidence={k:v.copy(deep=True) for k,v in partial.items()}
            if scale!=1:
                for key in ('old_x','x','fee'):evidence['ledger'][key]*=scale
            money=assemble(market,{t:x*scale for t,x in positions.items()});money.update(evidence,**context_tables(cache))
            money['source_calendar']=pd.DataFrame(dict(date=dates))
            view=dict(tables=money,market=market,metadata=dict(policy_id=name,offset=offset,policy_years=selected,
                input_arrays=input_proof(market),input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
            rate_evidence(view);views[view_name]=view
        return dict(views=views)
    except BaseException as e:
        e.c121_partial=partial;raise


def callbacks(full,standard,original,descriptors):
    cache=SourceCache();result={n:lambda s=n[-2:]:control_result(full,standard,original,descriptors[s]) for n in CONTROL_IDS}
    result.update({n:lambda n=n:central_result(full,n,cache=cache) for n in DIAGNOSTICS+CENTRES})
    return result
