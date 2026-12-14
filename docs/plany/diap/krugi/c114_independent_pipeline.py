"""Own C114 ballots/events, frozen own110 B0, and own107 financial reducers."""
import numpy as np
import pandas as pd
from c102_provenance import digest
from c107_book import prepare_market_boundary
from c107_independent_book import assemble,score_result
from c109_independent_controls import control_result
from c109_inputs import input_proof
from c106_book import rate_evidence,input_inventory
from c112_independent_book import context_tables,tagged,SOURCE_FIELDS
from c110_independent_execution import simulate
from c114_independent_source import normalize,contexts,ballots,generate,EVENT,TRIPLES,require

CENTRES=tuple(f'C114:S{s}-{m}' for s in (5,6) for m in (1,2,3))
DECISIONS=['ticker','source_id','bar','decision_time','action','selected','reason']
CANCEL=['ticker','source_id','bar','timestamp','reason']
LEDGER=['ticker','bar','timestamp','old_x','x','delta_x','fee','price','source_id','reason','cap']


class SourceCache:
    def __init__(self):
        self.contexts={};self.raw={};self.error=None;self.key=None;self.ballots={};self.generated={}

    def source(self,market,name,h):
        key=digest({k:v for k,v in market.items() if k!='klyuch'})
        if self.key is not None and key!=self.key:raise ValueError('C114 changed cached source inputs')
        if self.key is None:
            self.raw,self.error=normalize(market['bary']);self.contexts=contexts(self.raw,self.error);self.key=key
        if h not in self.ballots:self.ballots[h]=ballots(self.contexts,h)
        if (name,h) not in self.generated:self.generated[name,h]=generate(self.contexts,name,h,self.ballots[h])
        return self.generated[name,h]


def orders(ctx,events,strategy,ticker):
    value=simulate(ctx,dict(events=events),'B0-'+strategy)
    rows=[]
    for r in value['decisions'].itertuples():
        selected=bool(r.accepted)
        reason='warmup' if r.reason=='warmup' else 'selected' if selected else 'occupied_or_closed_day'
        rows.append(dict(ticker=ticker,source_id=r.source_id,bar=int(r.bar),
            decision_time=r.timestamp,action='source',selected=selected,reason=reason))
    ledger=tagged(value['ledger'].reindex(columns=LEDGER[1:]),ticker)
    cancelled=[]
    for r in value['entry_fills'].itertuples():
        if not r.executed:cancelled.append(dict(ticker=ticker,source_id=r.source_id,bar=int(r.bar),timestamp=r.timestamp,reason='fill_guard'))
    return value['position'],pd.DataFrame(rows,columns=DECISIONS),ledger,pd.DataFrame(cancelled,columns=CANCEL)


def execute(cache,generated,strategy,partial=False):
    positions={};decisions=[];ledger=[];cancellations=[]
    for ticker,ctx in cache.contexts.items():
        execution_ctx=ctx
        if partial:
            raw=cache.raw[ticker];raw=raw.loc[raw.vremya<cache.error[0]].reset_index(drop=True).copy()
            raw['bar']=np.arange(len(raw));raw['den']=raw.vremya.dt.normalize()
            raw['decision_time']=raw.vremya+pd.Timedelta(minutes=10)
            execution_ctx=dict(ctx,bars=raw)
        if len(execution_ctx['bars'])==0:positions[ticker]=np.zeros(0);continue
        events=generated['events'].loc[generated['events'].ticker==ticker]
        x,d,l,c=orders(execution_ctx,events,strategy,ticker)
        positions[ticker]=x;decisions.append(d);ledger.append(l);cancellations.append(c)
    combine=lambda parts,columns:pd.concat([p for p in parts if len(p)] or parts[:1],ignore_index=True) if parts else pd.DataFrame(columns=columns)
    return positions,combine(decisions,DECISIONS),combine(ledger,LEDGER),combine(cancellations,CANCEL)


def central_result(market,name,*,cache=None,years=None,h=30):
    cache=SourceCache() if cache is None else cache
    partial={'events':pd.DataFrame(columns=EVENT),'triples':pd.DataFrame(columns=TRIPLES),
        'decisions':pd.DataFrame(columns=DECISIONS),'ledger':pd.DataFrame(columns=LEDGER),'cancellations':pd.DataFrame(columns=CANCEL)}
    try:
        require(name in CENTRES,'Unknown C114 centre');strategy=name[5:7]
        require(type(h) is int and h in (20,30,40),'Invalid h')
        require('dni' in market and len(market['dni'])>0,'Missing financial calendar')
        calendar=pd.DatetimeIndex(market['dni'])
        expected=pd.DatetimeIndex(sorted({t for b in market['bary'].values() for t in pd.to_datetime(b.vremya).dt.normalize()}))
        require(calendar.equals(expected),'Financial calendar differs from raw union')
        policy=sorted({d.year for d in calendar if d.year>=2015}) if years is None else list(years)
        require(all(type(y) is int for y in policy) and len(set(policy))==len(policy) and set(policy)=={d.year for d in calendar if d.year>=2015},'Bad policy years')
        market=prepare_market_boundary(market);generated=cache.source(market,name,h);partial.update(generated)
        positions,decisions,ledger,cancellations=execute(cache,generated,strategy,partial=cache.error is not None)
        partial.update(decisions=decisions,ledger=ledger,cancellations=cancellations)
        if cache.error is not None:raise ValueError('C114 raw DOMAIN_ERROR '+str(cache.error))
        tables=assemble(market,positions);tables.update(generated,decisions=decisions,ledger=ledger,cancellations=cancellations)
        tables.update(context_tables(cache));tables['source_calendar']=pd.DataFrame(dict(date=calendar))
        raw={t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
        view=dict(tables=tables,market=market,metadata=dict(policy_id=name,h=h,policy_years=policy,
            input_arrays=input_proof(market),input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
        rate_evidence(view)
        return dict(views={'primary':view})
    except BaseException as error:
        error.c114_partial=partial
        raise


def callbacks(full,standard,original,descriptors):
    cache=SourceCache();result={n:lambda n=n:central_result(full,n,cache=cache) for n in CENTRES}
    for strategy in ('S5','S6'):
        result['C114:CTRL-'+strategy]=lambda s=strategy:control_result(full,standard,original,descriptors[s])
    return result
