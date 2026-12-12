"""Union of original comparisons, with table-taking logical views and own2e-12."""
import json
import numpy as np
import pandas as pd
from c109_independent_saved_money import close,compare_frame
from c109_independent_compare import _candidate
from c109_compare import frames_equal,models_equal,numbers_equal
from c109_independent_stage import NAMES
from postcheck_c109_parameter_audit import inventory,logical_view


SHARED=dict(paper_campaigns=['sample_id','ticker','centre_id','signal_time','signal_bar',
    'ready','defined','namespace','status','label_end','y_exc','nominal','rf_cost','ticks','U','U_ticks',
    'entry_bar','exit_bar','window_start','window_end','eligible','paper_eligible','anchor','lower',
    'target','deadline_days','A','P','C','W','Q0',*[f'x{i}' for i in range(8)],*[f'b{i}' for i in range(8)]],
    opportunities=['sample_id','ticker','day','signal_bar','signal_time','ready','eligible','anchor',
    'lower','target','deadline_days','A','P','C','W','Q0','parameter',*[f'x{i}' for i in range(8)],*[f'b{i}' for i in range(8)]])
KEYS={'model_fits':['fit_cutoff','group'],'model_selected':['model_id','head','selected_order'],
    'model_trace':['model_id','head','stage','path'],'ridge_moments':['model_id','head'],
    'model_predictions':['clock','ticker','model_id','head'],'paper_campaigns':['sample_id'],
    'paper_days':['sample_id','den'],'paper_ledger':['sample_id','bar'],
    'opportunities':['ticker','signal_time'],'campaigns':['ticker','campaign'],
    'decisions':['ticker','bar','phase'],'states':['ticker','bar']}


def compare_paper_days(author,independent):
    """Check AUTHOR-only daily totals against saved independent fills."""
    days=author['paper_days']
    other=independent['paper_days']
    keys=KEYS['paper_days']
    totals=['vhody','oborot','komissiya']
    if days.empty or other.empty or set(totals).issubset(other):
        frames_equal(days,other,keys)
        return
    if set(totals)&set(other) or not set(totals).issubset(days):
        raise ValueError('Partial paper-day financial schema')
    if days.duplicated(keys).any() or other.duplicated(keys).any():
        raise ValueError('Duplicate paper day')
    frames_equal(days,other,keys,[c for c in days if c not in totals])
    ledger=independent['paper_ledger']
    if not np.isfinite(ledger[['delta_x','fee']].to_numpy(float)).all():
        raise ValueError('Nonfinite paper fill')
    fills=pd.DataFrame(dict(sample_id=ledger.sample_id,den=pd.to_datetime(ledger.timestamp).dt.normalize(),
        vhody=(ledger.delta_x>0).astype(int),oborot=ledger.delta_x.abs(),komissiya=ledger.fee))
    daily=fills.groupby(keys,dropna=False)[totals].sum()
    index=pd.MultiIndex.from_frame(other[keys])
    outside=daily.index[~daily.index.isin(index)]
    if len(outside):
        # Unfinished papers retain fills but publish no daily labels.
        papers=independent['paper_campaigns']
        unfinished=set(papers.loc[papers.status=='unfinished','sample_id'])
        if not set(outside.get_level_values('sample_id')) <= unfinished-set(other.sample_id):
            raise ValueError('Paper fill outside saved paper days')
    # A recorded day without executions has zero entries, turnover and fees.
    expected=daily.reindex(index,fill_value=0).reset_index()
    frames_equal(days,expected,keys,keys+totals)


def primary_tables(author,independent):
    _candidate(independent,author)
    compare_paper_days(author,independent)
    for table,keys in KEYS.items():
        if table=='paper_days':continue
        columns=SHARED.get(table,list(author[table].columns))
        if table=='campaigns':columns=['ticker','campaign','entry_bar','exit_bar','entry','exit','status',
            'model_id','fit_cutoff','lower','target','deadline_days','cap']
        frames_equal(author[table],independent[table],keys,columns)
    models_equal(author['model_models'],independent['model_models'])


def compare_tables(a,b,am,bm,candidate):
    if not close(am,bm):raise ValueError('Own2e-12 full metric schema/value differs')
    error=numbers_equal(am,bm)
    compare_frame(a['positions'],b['positions'],['ticker','bar'],['vremya','position'],exact=True)
    frames_equal(a['positions'],b['positions'],['ticker','bar'],['ticker','bar','vremya','position'],tolerance=0.)
    compare_frame(a['dni'],b['dni'],['ticker','den'],['net','eksp','vhody','oborot','komissiya'])
    for table,keys in (('dni',['ticker','den']),('best5_reduced_days',['ticker','den']),
            ('best5_ranking',['rank']),('best5_selected',['rank'])):
        frames_equal(a[table],b[table],keys)
    for table in ('best5_ranking','best5_selected'):
        compare_frame(a[table],b[table],['rank'],['trade_id','ticker','vhod','removed'],exact=True)
    if candidate:primary_tables(b,a)
    delta=abs(a['dni'].sort_values(['ticker','den']).net.to_numpy(float)-b['dni'].sort_values(['ticker','den']).net.to_numpy(float))
    return int(a['positions'].ticker.nunique()),max(error,float(delta.max()) if len(delta) else 0.)


def compare_roles(context):
    ar,_,_,ae,_=inventory(context,'independent');br,_,_,be,_=inventory(context,'author')
    if [e['name'] for e in ae]!=[e['name'] for e in be]:raise ValueError('Role callbacks differ')
    arrays=views=0;maximum=0.
    for aevent,bevent in zip(ae,be):
        name=aevent['name'];a=json.loads((ar/aevent['manifest']).read_text());b=json.loads((br/bevent['manifest']).read_text())
        if set(a['views'])!=set(b['views']):raise ValueError('Role view inventory differs')
        for key,av in a['views'].items():
            bv=b['views'][key]
            at,_=logical_view(ar,av,name,'independent',context);bt,_=logical_view(br,bv,name,'author',context)
            count,error=compare_tables(at,bt,av['metrics'],bv['metrics'],name in NAMES)
            arrays+=count;views+=1;maximum=max(maximum,error)
    if arrays!=238 or views!=14:raise ValueError('Comparison must retain14views/238arrays')
    return dict(status='CANONICAL_CONTENT_PASS',arrays=arrays,views=views,
        exact_models_actions=True,max_abs_money_error=maximum,fit_calls=0,historical_reruns=0)
