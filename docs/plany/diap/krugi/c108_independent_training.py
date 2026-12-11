"""Own strict expanding annual head selection, no sign/class filters."""
import math
import numbers
import pandas as pd
from c108_independent_fit import bins,fit,predict


def select(samples,year,head):
    cutoff=pd.Timestamp(int(year),1,1)
    chosen=[r for r in samples if r.get('defined') and r.get('status')=='closed'
        and pd.Timestamp(r['signal_time'])>=pd.Timestamp('2014-01-01')
        and pd.notna(r['label_end']) and pd.Timestamp(r['label_end'])<cutoff]
    chosen.sort(key=lambda r:(pd.Timestamp(r['signal_time']),r['ticker'],
        r.get('paper_id',r['centre_id']),pd.Timestamp(r.get('node_time',r['signal_time']))))
    return chosen


def annual(population,name,years=None,ablation=False):
    calendar=population['context']['calendar']
    years=sorted({int(y) for y in (calendar.year if years is None else years) if int(y)>=2015})
    heads=(('FRESH',) if ablation else ('M1',)) if name.endswith('-1') else ('N','D') if name.endswith('-2') else ('FRESH','CONT')
    result={}
    for year in years:
        result[year]={}
        for head in heads:
            rows=select(population['nodes'] if head=='CONT' else population['papers'],year,head)
            result[year][head]=fit_rows(rows,head,year)
    return result


def fit_rows(rows,head,year):
    answer=dict(year=int(year),head=head,selected_ids=[r['sample_id'] for r in rows],
                valid=False,model=None,reason='support<1000',n=len(rows))
    if len(rows)<1000:
        return answer
    if any(r['features'] is None or any(not math.isfinite(float(x)) for x in r['features']) for r in rows):
        answer['reason']='invalid selected feature';return answer
    matrix=bins([r['features'] for r in rows],head)
    targets=[r['targets'][head] for r in rows]
    if any(not isinstance(v,numbers.Integral) or isinstance(v,bool) for v in targets):
        answer['reason']='invalid selected target';return answer
    answer.update(valid=True,reason='fit',model=fit(matrix,targets,histogram=True),
                  target_ticks=targets,bins=matrix)
    return answer


def forecast(heads,head,x):
    f=heads.get(head)
    if not f or not f['valid'] or x is None:
        return None
    return predict(f['model'],bins([x],head))[0]
