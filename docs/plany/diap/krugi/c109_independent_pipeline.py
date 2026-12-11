"""Own C109 genuine raw→features/papers→cutoff fits→actual actions/book route."""
import pandas as pd
import hashlib
from c109_independent_papers import paper_samples
from c109_independent_training import train_schedule,parameter_for
from c109_independent_execution import execute
from c109_independent_book import assemble
from c109_independent_tables import model_tables,typed,canonical
from c107_book import prepare_market_boundary
from c109_inputs import input_proof
from c109_independent_rates import attach

NAMES=tuple(f'S{s}-{m}' for s in (5,6) for m in (1,2,3))
R_YEARS=tuple(range(2015,2022))


def input_digest(market):
    h=hashlib.sha256()
    from c109_independent_proof import sources,environment,ROOT,FACTS
    for path in sorted(sources()):
        h.update(str(path.relative_to(ROOT)).encode());h.update(path.read_bytes())
    for relative in FACTS:
        h.update(relative.encode());h.update((ROOT/relative).read_bytes())
    h.update(canonical(environment()).encode())
    for ticker,raw in sorted(market['bary'].items()):
        h.update(ticker.encode());h.update(str(list(raw.columns)).encode())
        h.update(str(list(map(str,raw.dtypes))).encode())
        h.update(pd.util.hash_pandas_object(raw,index=True).to_numpy('<u8').tobytes())
    h.update(pd.util.hash_pandas_object(market['stavka'],index=True).to_numpy('<u8').tobytes())
    return h.hexdigest()


def _opportunities(rows,executed):
    opp=rows.drop(columns=['features','bins','levels'],errors='ignore').copy()
    if 'peer_ids' in opp:
        opp['peer_ids']=opp.peer_ids.map(canonical)
    predictions={}
    for result in executed.values():
        for r in result['model_predictions'].to_dict('records'):
            predictions[(r['ticker'],r['clock'],r['head'])]=r
    for head,column in (('return','score_ticks'),('utility','utility_score_ticks')):
        opp[column]=[predictions.get((r.ticker,r.signal_time,head),{}).get('score_ticks')
                     for r in opp.itertuples()]
    return opp


def _merge(executed,key,columns):
    parts=[]
    for ticker,result in executed.items():
        part=result[key].copy();part['ticker']=ticker
        parts.append(part)
    frame=pd.concat(parts,ignore_index=True)
    return frame.reindex(columns=list(dict.fromkeys(columns+list(frame.columns))))


def central_result(market,name,*,parameter=None,ablation=False,years=None,cache=None):
    parameter=parameter_for(name,parameter)
    market=prepare_market_boundary(market)
    cache={} if cache is None else cache
    signature=input_digest(market)
    if cache.get('input_digest')!=signature:
        cache.clear();cache['input_digest']=signature
    prepared=cache.get('context')
    population=paper_samples(market,name,parameter,context=prepared)
    cache['context']=population['context'];context=population['context']
    policy_years=sorted({int(y) for y in (context['calendar'].year if years is None else years) if int(y)>=2015})
    if not policy_years:
        raise ValueError('at least one declared policy year required')
    times=pd.DatetimeIndex(sorted({pd.Timestamp(t) for raw in market['bary'].values() for t in raw.vremya}))
    observed=times.union(times+pd.Timedelta(minutes=10))
    schedule=train_schedule(population['samples'],name,policy_years,observed_times=observed,
                            parameter=parameter,ablation=ablation)
    opportunities=population['opportunities']
    executed=execute(market['bary'],opportunities,schedule,name,ablation=ablation)
    tables=assemble(market,{ticker:value['position'] for ticker,value in executed.items()})
    tables.update(model_tables(schedule,population['samples']),paper_campaigns=population['samples'],
        paper_days=population['paper_days'],paper_ledger=population['paper_ledger'])
    opp=_opportunities(opportunities,executed)
    tables.update(opportunities=opp,events=opp.copy(),ranks=pd.DataFrame(columns=['clock','ticker','rank']),
        ledger=_merge(executed,'ledger',['ticker','bar','timestamp','old_x','x','delta_x','fee','reason',
            'signal_bar','campaign','model_id','fit_cutoff']),
        campaigns=_merge(executed,'campaigns',['ticker','campaign','entry_bar','exit_bar','entry','exit','exit_reason',
            'status','model_id','model_sha256','fit_id','fit_cutoff','model_year','group','signal_bar','signal_time',
            'sample_id','lower','target','deadline_days','cap','entry_time','exit_time','deadline']),
        decisions=_merge(executed,'decisions',['ticker','bar','phase','clock','signal_bar','action','model_id','fit_cutoff','score_ticks']),
        states=_merge(executed,'states',['ticker','bar','vremya','closedtimestamp','position','campaign','pending']),
        model_predictions=_merge(executed,'model_predictions',['year','fit_cutoff','fit_id','model_id','group','head',
            'role','clock','ticker','score_ticks']+['b'+str(i) for i in range(8)]))
    calendar=context['calendar']
    tables['source_calendar']=pd.DataFrame(dict(date=calendar,cal=[1]+[
        (calendar[i]-calendar[i-1]).days for i in range(1,len(calendar))],
        annual_rate=market['stavka'].reindex(calendar).to_numpy(float)))
    tables={key:typed(frame) for key,frame in tables.items()}
    metadata=dict(contract='C109',implementation='independent',name=name,parameter=parameter,
        ablation=bool(ablation),policy_years=policy_years,
        bundle_states=len(schedule),head_states=sum(len(b['models']) for b in schedule),
        bundle_requests=sum(b['reason']!='not_requested' for b in schedule),
        model_requests=sum(len(b['models']) for b in schedule if b['reason']!='not_requested'),
        actual_trained_heads=sum(m is not None for b in schedule for m in b['models'].values()),
        independent='Own weighted/ridge/U/cold/execution; immutable own107/108 features/teacher/book reused',
        shared='c103 normalize/standard_days; bounded ETL only at separately authorized runner',
        input_arrays=input_proof(market))
    return dict(views={'primary':attach(dict(tables=tables,metadata=metadata,market=market))})
