"""Independent first-wave C113 source/teacher/models/B0/actions/linear money."""
import numpy as np
import pandas as pd
from c102_provenance import digest
from c107_book import prepare_market_boundary
from c107_independent_book import assemble,score_result
from c109_independent_controls import control_result
from c109_inputs import input_proof
from c106_book import rate_evidence,input_inventory
from c112_independent_book import SourceCache as NativeCache,context_tables,tagged,SOURCE_FIELDS
from c110_independent_execution import simulate
from c113_independent_models import score
from c113_independent_teacher import features,BG,DAYS
from c113_independent_clock import Clock

CENTRES=tuple(f'C113:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROLS=('C113:CTRL-S5','C113:CTRL-S6')
PRED=['ticker','source_id','bar','at','c','cutoff','mean','ratio','admitted','intent']
LEDGER=['ticker','bar','timestamp','old_x','x','delta_x','fee','price','source_id','reason','cap']


class SourceCache(NativeCache):
    def __init__(self):
        super().__init__();self.clock=Clock();self.scores={};self.partial_predictions=[]


def prediction_records(cache,generated,market,name,years):
    strategy=name[5:7];mechanism=int(name[-1]);records=[];masks={t:{} for t in generated}
    cache.partial_predictions=records
    events=[(pd.Timestamp(r['signal_time']),t,r) for t,g in generated.items() for r in g['events'].to_dict('records')]
    for at,ticker,event in sorted(events,key=lambda x:(x[0],x[1])):
        row=dict(ticker=ticker,source_id=event['source_id'],bar=int(event['bar']),at=at.isoformat(),
            c='',cutoff='',mean='',ratio='',admitted=False,intent=False)
        if bool(event['admission_ready']) and at.year>=2015 and at.year in years:
            _,c=features(cache.contexts[ticker],pd.Timestamp(event['signal_start']),strategy)
            try:
                snap=cache.clock.get(at,strategy,market,cache,generated)
            except BaseException as error:
                error.c113_partial_predictions=pd.DataFrame(records,columns=PRED)
                raise
            key=(strategy,snap['cutoff'],c,mechanism)
            if key not in cache.scores:cache.scores[key]=score(snap,c,mechanism)
            mean,ratio,admitted=cache.scores[key]
            row.update(c=''.join(map(str,c)),cutoff=snap['cutoff'],
                mean='' if mean is None else str(mean),ratio='' if ratio is None else str(ratio),admitted=bool(admitted))
        masks[ticker][event['source_id']]=row['admitted'];records.append(row)
    return records,masks


def actual_tables(cache,generated,masks,strategy,predictions,market):
    positions={};ledgers=[];instructions=set()
    for ticker,ctx in cache.contexts.items():
        events=generated[ticker]['events'].copy(deep=True)
        events['admission_ready']=[bool(r.admission_ready and masks[ticker][r.source_id]) for r in events.itertuples()]
        result=simulate(ctx,dict(events=events),'B0-'+strategy)
        positions[ticker]=result['position']
        ledgers.append(tagged(result['ledger'].reindex(columns=LEDGER[1:]),ticker))
        instructions.update(result['instructions'].source_id.tolist())
    for row in predictions:row['intent']=row['source_id'] in instructions
    tables=assemble(market,positions)
    tables['ledger']=pd.concat([x for x in ledgers if len(x)] or ledgers[:1],ignore_index=True)
    tables['events']=pd.concat([g['events'] for g in generated.values()],ignore_index=True)
    tables['predictions']=pd.DataFrame(predictions,columns=PRED)
    tables.update(context_tables(cache))
    tables['source_calendar']=pd.DataFrame(dict(date=pd.DatetimeIndex(market['dni'])))
    return tables


def _central_result(market,name,*,cache=None,years=None):
    if name not in CENTRES:raise ValueError('Unknown fixed C113 centre')
    if 'dni' not in market or len(market['dni'])==0:raise ValueError('Missing financial calendar')
    calendar=pd.DatetimeIndex(market['dni'])
    observed=pd.DatetimeIndex(sorted(set(t for b in market['bary'].values() for t in pd.to_datetime(b.vremya).dt.normalize())))
    if calendar.tz is not None or calendar.hasnans or not calendar.equals(observed):
        raise ValueError('Financial calendar must equal union raw dates')
    market=prepare_market_boundary(market);cache=SourceCache() if cache is None else cache
    years=sorted({d.year for d in pd.DatetimeIndex(market['dni']) if d.year>=2015}) if years is None else list(years)
    expected={d.year for d in calendar if d.year>=2015}
    if any(type(y) is not int for y in years) or len(set(years))!=len(years) or set(years)!=expected:
        raise ValueError('Policy years must equal observed financial years')
    strategy=name[5:7];generated=cache.source(market,strategy,name)
    predictions,masks=prediction_records(cache,generated,market,name,years)
    tables=actual_tables(cache,generated,masks,strategy,predictions,market)
    snapshots,background,days,counts=cache.clock.records(strategy)
    tables.update(snapshots=pd.DataFrame(snapshots,columns=['cutoff','payload']),
        background=pd.DataFrame(background,columns=BG),bg_days=pd.DataFrame(days,columns=DAYS))
    raw={t:b[[k for k in SOURCE_FIELDS if k in b]] for t,b in sorted(market['bary'].items())}
    view=dict(tables=tables,market=market,metadata=dict(input_arrays=input_proof(market),
        input_bar_inventory=input_inventory(market),source_digest=digest(raw),policy_years=years,
        policy_id=name,fit_requests=len(snapshots),trained_snapshots=sum(
            snap['status']=='VALID' for (s,_),snap in cache.clock.snapshots.items() if s==strategy),
        teacher_requests=len(background),owner=cache.owner[strategy],support_counts=counts,
        source_fields=list(SOURCE_FIELDS),source_raw_table='positions',
        book='own frozen107 whole-day/W5/metrics; own110B0; ownBGsupport/models/teacher'))
    rate_evidence(view)
    return dict(views={'primary':view})


def callbacks(full,standard,original,descriptors):
    cache=SourceCache();result={n:lambda n=n:central_result(full,n,cache=cache) for n in CENTRES}
    for name in CONTROLS:
        strategy=name[-2:]
        result[name]=lambda s=strategy:control_result(full,standard,original,descriptors[s])
    return result



def central_result(market,name,*,cache=None,years=None):
    cache=SourceCache() if cache is None else cache
    cache.partial_predictions=[]
    try:
        return _central_result(market,name,cache=cache,years=years)
    except BaseException as error:
        strategy=name[5:7] if isinstance(name,str) else ''
        snapshots,background,days,_=cache.clock.records(strategy)
        error.c113_partial=dict(snapshots=pd.DataFrame(snapshots,columns=['cutoff','payload']),
            background=pd.DataFrame(background,columns=BG),bg_days=pd.DataFrame(days,columns=DAYS),
            predictions=getattr(error,'c113_partial_predictions',pd.DataFrame(cache.partial_predictions,columns=PRED)))
        raise
