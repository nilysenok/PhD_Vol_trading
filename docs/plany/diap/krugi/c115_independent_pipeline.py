"""Independent first-native/evening-exact/B0/whole-position C115 pipeline."""
import pandas as pd
from c102_provenance import digest
from c107_book import prepare_market_boundary
from c107_independent_book import assemble,score_result
from c109_independent_controls import control_result
from c109_inputs import input_proof
from c106_book import rate_evidence,input_inventory
from c112_independent_book import context_tables,SOURCE_FIELDS
from c114_independent_source import normalize,contexts,require
from c114_independent_pipeline import execute,DECISIONS,LEDGER,CANCEL
from c115_independent_math import threshold
from c115_independent_source import source_tables,evening,EVENING,EVENT
from c112_independent_schema import frame

CENTRES=tuple(f'C115:S{s}-{m}' for s in (5,6) for m in (1,2,3))


class SourceCache:
    def __init__(self):
        self.key=None;self.raw={};self.error=None;self.contexts={};self.sources={};self.observations={}

    def source(self,market,strategy):
        key=digest({k:v for k,v in market.items() if k!='klyuch'})
        if self.key is not None and key!=self.key:raise ValueError('Changed C115 cached inputs')
        if self.key is None:
            self.raw,self.error=normalize(market['bary']);self.contexts=contexts(self.raw,self.error);self.key=key
        if strategy not in self.sources:self.sources[strategy]=source_tables(self.contexts,strategy)
        return self.sources[strategy]


def central_result(market,name,*,cache=None,years=None,q=(3,5)):
    cache=SourceCache() if cache is None else cache
    partial=dict(sources=frame('events'),evening=pd.DataFrame(columns=EVENING),events=pd.DataFrame(columns=EVENT),
        decisions=pd.DataFrame(columns=DECISIONS),ledger=pd.DataFrame(columns=LEDGER),cancellations=pd.DataFrame(columns=CANCEL))
    try:
        require(name in CENTRES,'Unknown C115 centre');threshold(q)
        require('dni' in market and len(market['dni'])>0,'Missing calendar')
        dates=pd.DatetimeIndex(market['dni'])
        expected=pd.DatetimeIndex(sorted({d for b in market['bary'].values() for d in pd.to_datetime(b.vremya).dt.normalize()}))
        require(dates.equals(expected),'Financial calendar differs from raw union')
        policy=sorted({d.year for d in dates if d.year>=2015}) if years is None else list(years)
        require(all(type(y) is int for y in policy) and len(set(policy))==len(policy) and set(policy)=={d.year for d in dates if d.year>=2015},'Bad policy years')
        market=prepare_market_boundary(market);strategy=name[5:7]
        sources=cache.source(market,strategy);partial['sources']=sources
        generated=evening(cache.contexts,sources,name,q,cache.error,cache.observations);partial.update(generated)
        positions,decisions,ledger,cancel=execute(cache,generated,strategy,partial=cache.error is not None)
        decisions['selected']=decisions.selected.astype(bool)
        partial.update(decisions=decisions,ledger=ledger,cancellations=cancel)
        if cache.error is not None:raise ValueError('C115 raw DOMAIN_ERROR '+str(cache.error))
        tables=assemble(market,positions);tables.update(partial);tables.update(context_tables(cache))
        tables['source_calendar']=pd.DataFrame(dict(date=dates))
        raw={t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
        view=dict(tables=tables,market=market,metadata=dict(policy_id=name,q=list(q),policy_years=policy,
            input_arrays=input_proof(market),input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
        rate_evidence(view)
        return dict(views={'primary':view})
    except BaseException as error:
        error.c115_partial=partial
        raise


def callbacks(full,standard,original,descriptors):
    cache=SourceCache();result={n:lambda n=n:central_result(full,n,cache=cache) for n in CENTRES}
    for strategy in ('S5','S6'):
        result['C115:CTRL-'+strategy]=lambda s=strategy:control_result(full,standard,original,descriptors[s])
    return result
