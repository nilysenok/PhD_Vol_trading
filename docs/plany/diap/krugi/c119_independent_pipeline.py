"""Independent first-native/evening-exact/B0/whole-position C119 pipeline."""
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
from c119_independent_source import generate,EVENING,EVENT

CENTRES=tuple(f'C119:S{s}-{m}' for s in (5,6) for m in (1,2,3))


class SourceCache:
    def __init__(self):
        self.key=None;self.raw={};self.error=None;self.contexts={};self.observations={}

    def source(self,market,name,offset):
        key=digest({z:v for z,v in market.items() if z!='klyuch'})
        if self.key is not None and key!=self.key:raise ValueError('Changed C119 cached inputs')
        if self.key is None:
            self.raw,self.error=normalize(market['bary']);self.contexts=contexts(self.raw,self.error);self.key=key
        key=(name,offset)
        if key not in self.observations:self.observations[key]=generate(self.contexts,name,offset,self.error)
        return self.observations[key]



def central_result(market,name,*,cache=None,years=None,offset=0):
    cache=SourceCache() if cache is None else cache
    partial=dict(evening=pd.DataFrame(columns=EVENING),events=pd.DataFrame(columns=EVENT),
        decisions=pd.DataFrame(columns=DECISIONS),ledger=pd.DataFrame(columns=LEDGER),orders=pd.DataFrame(columns=ORDERS))
    try:
        require(name in CENTRES,'Unknown C119 centre');require(type(offset) is int and offset in (-1,0,1),'Invalid offset')
        require('dni' in market and len(market['dni'])>0,'Missing calendar')
        dates=pd.DatetimeIndex(market['dni'])
        expected=pd.DatetimeIndex(sorted({d for b in market['bary'].values() for d in pd.to_datetime(b.vremya).dt.normalize()}))
        require(dates.equals(expected),'Financial calendar differs from raw union')
        policy=sorted({d.year for d in dates if d.year>=2015}) if years is None else list(years)
        require(all(type(y) is int for y in policy) and len(set(policy))==len(policy) and set(policy)=={d.year for d in dates if d.year>=2015},'Bad policy years')
        market=prepare_market_boundary(market);strategy=name[5:7]
        generated=cache.source(market,name,offset);partial.update(generated)
        horizon=cache.error[0] if cache.error is not None else max(b.vremya.max() for b in cache.raw.values() if len(b))+pd.Timedelta(minutes=10)
        positions,decisions,ledger,orders=execute(cache,generated,horizon)
        partial.update(decisions=decisions,ledger=ledger,orders=orders)
        if cache.error is not None:raise ValueError('C119 raw DOMAIN_ERROR '+str(cache.error))
        tables=assemble(market,positions);tables.update(partial);tables.update(context_tables(cache))
        tables['source_calendar']=pd.DataFrame(dict(date=dates))
        raw={t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
        view=dict(tables=tables,market=market,metadata=dict(policy_id=name,offset=offset,policy_years=policy,
            input_arrays=input_proof(market),input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
        rate_evidence(view)
        return dict(views={'primary':view})
    except BaseException as error:
        error.c119_partial=partial
        raise


def callbacks(full,standard,original,descriptors):
    cache=SourceCache();result={n:lambda n=n:central_result(full,n,cache=cache) for n in CENTRES}
    for strategy in ('S5','S6'):
        result['C119:CTRL-'+strategy]=lambda s=strategy:control_result(full,standard,original,descriptors[s])
    return result
