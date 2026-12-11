"""Prepared independent checker122. No I/O at import; NEVER run before root signal.

Only future authorized CLI: --opened122 --output /tmp/result.json
Data-only production loaders are shared. Strategy/metric code is independent.
"""
import argparse
import contextlib
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from gate38_core import TICKERS, simulate, as_frame, evaluate, START, END

ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
CEL=ROOT/'docs/plany/trend/cel'
S3='S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv'
S4='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'
TOL=1e-12


def authorize(opened122):
    if opened122 is not True:
        raise PermissionError('Requires separate root signal AFTER recorded opening122')


def strict_upper(filters,last):
    if not filters:raise ValueError('Arrow filters missing before I/O')
    groups=[filters] if isinstance(filters[0],tuple) else filters
    for group in groups:
        upper=False
        for col,op,value in group:
            if col in ('date','datetime','begin','timestamp') and op=='<':
                limit=pd.Timestamp(value)
                upper |= limit<=last+pd.Timedelta(days=1)
        if not upper:raise ValueError('Every Arrow branch needs strict upper date filter')


@contextlib.contextmanager
def bounded_arrow(last,reads):
    original=pd.read_parquet
    def checked(path,*args,**kwargs):
        strict_upper(kwargs.get('filters'),last)
        if any(s in str(path).lower() for s in ('test_locked','/fwd/','heldout')):
            raise PermissionError('Forbidden source')
        reads.append({'path':str(path),'filters':str(kwargs['filters'])})
        q=original(path,*args,**kwargs)
        for col in ('date','datetime','begin','timestamp'):
            if col in q and len(q) and pd.to_datetime(q[col]).max().normalize()>last:
                raise ValueError('Loader returned out-of-bounds rows: '+col)
        return q
    pd.read_parquet=checked
    try:yield
    finally:pd.read_parquet=original


def load_market(opened122,reads):
    authorize(opened122)
    sys.path.insert(0,str(ROOT/'scripts/trend'))
    import cel_dannye as D
    import cel_dannye3 as D3
    import cel_div as DIV
    if list(D.TICKERS)!=TICKERS or pd.Timestamp(D.LAST['vorota'])!=END:
        raise ValueError('Data-contract mismatch')
    with bounded_arrow(END,reads),D.gate():
        raw=D3.load_market3('vorota')
        # Shared data-only corporate calendar; no Bundle/strategy import.
        events=DIV.events_by_ticker(DIV.read_svod('vorota'),raw.cal['D'])
        DIV.check_events(raw,events)
        mk=DIV.with_dividends(raw,events,False)
    for tf,bars in mk.bars.items():
        if set(bars)!=set(TICKERS):raise ValueError('Missing ticker '+tf)
        for b in bars.values():
            if b.day.max()>np.datetime64(END,'D'):raise ValueError('Market upper bound')
    if mk.ref['idx'][0].max()>np.datetime64(END,'D') or mk.rate.index.max()>END:
        raise ValueError('Index/rate bound')
    return mk


def opening_row(opened122):
    authorize(opened122)
    with (CEL/'vorota.csv').open(newline='',encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if r['num']=='122']
    if len(rows)!=1 or rows[0]['s3']!=S3 or rows[0]['s4']!=S4:
        raise ValueError('Only recorded122 G8C02 + fixed S3h may be checked')
    return rows[0]


def read_saved(strat,opened122,reads):
    authorize(opened122)
    if strat not in ('S3','S4'):raise ValueError(strat)
    name=S3 if strat=='S3' else S4
    path=CEL/'vorota'/'122'/(name+'.parquet')
    with bounded_arrow(END,reads):
        q=pd.read_parquet(path,filters=[('date','>=',START),('date','<',END+pd.Timedelta(days=1))])
    required={'date','ticker','pos','g_close','g_next','cost','entries','scale'}
    if not required<=set(q) or not len(q):raise ValueError('Saved schema missing')
    q=q.copy();q['date']=pd.to_datetime(q.date)
    if q.duplicated(['date','ticker']).any() or set(q.ticker)!=set(TICKERS):
        raise ValueError('Saved row coverage/duplicates')
    if q.date.min()<START or q.date.max()>END:raise ValueError('Saved bounds')
    if not np.isfinite(q[list(required-{'date','ticker'})].to_numpy(float)).all():
        raise ValueError('Saved nonfinite')
    if not np.all(q.scale==17/3):raise ValueError('Unexpected saved scale')
    return q,path


def load_dissertation_rate(opened122):
    authorize(opened122)
    rows=[]
    with (ROOT/'docs/plany/trend/a_itog/stavka_dissertacii.csv').open() as f:
        for r in csv.DictReader(f):
            day=pd.Timestamp(r['date'])
            if START<=day<=END:rows.append((day,float(r['stavka_annual'])))
    if not rows:raise ValueError('Missing bounded dissertation rate')
    return pd.Series(dict(rows)).sort_index()


def compare(result,q):
    dates=result['dates'];errors={}
    for j,t in enumerate(TICKERS):
        z=q[q.ticker==t].sort_values('date');want=z.date.values.astype('datetime64[D]')
        ix=np.searchsorted(dates,want)
        if np.any(ix>=len(dates)) or not np.array_equal(dates[ix],want):
            raise ValueError('Saved date coverage')
        expected=(dates>=np.datetime64(START,'D'))&(dates<=np.datetime64(END,'D'))&result['M'][:,j]
        if not np.array_equal(dates[expected],want):raise ValueError('Missing saved M rows '+t)
        for key,col in [('P','pos'),('G','g_close'),('Gn','g_next'),('C','cost'),('E','entries')]:
            errors[key]=max(errors.get(key,0.),float(np.max(abs(result[key][ix,j]-z[col].values))))
        if not result['M'][ix,j].all():raise ValueError('M mismatch')
    if max(errors.values())>TOL:raise ValueError('Independent row mismatch '+str(errors))
    return errors


def perturb(mk,cutoff):
    bad=copy.deepcopy(mk)
    for bars in bad.bars.values():
        for b in bars.values():
            for field in ('c','o','h','l'):getattr(b,field)[b.day>cutoff]*=1.5
            if b.div is not None:b.div[b.day>cutoff]*=2
    dates,close=bad.ref['idx'];close[dates>cutoff]*=1.5
    mask=bad.rate.index>pd.Timestamp(cutoff)
    bad.rate.loc[mask]*=1.25
    return bad


def assert_aggregate_match(independent,saved):
    keys=['sharpe','return_calendar','drawdown_mean17','win_mean17',
          'win_mean_active','exposure_mean17','trades_calendar',
          'measure_mean17','measure_active','n_sessions','n_tickers']
    for key in keys:
        if abs(independent[key]-saved[key])>1e-10:
            raise ValueError('Aggregate mismatch '+key)


def compare_recorded(row,values,strat,opened122):
    authorize(opened122)
    for column,key in [('sharpe','sharpe'),('ret','return_252'),
                       ('dd','drawdown_mean17'),('wr','win_mean17'),
                       ('expo','exposure_mean17')]:
        if abs(float(row[strat+'_'+column])-values[key])>1e-8:
            raise ValueError('Recorded original aggregate mismatch '+strat+'_'+column)
    with (CEL/'vorota_k.csv').open(newline='',encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if r['num']=='122' and r['period']=='2022_2026']
    if len(rows)!=1:raise ValueError('Calendar122 row missing/duplicated')
    for column,key in [('sharpe','sharpe'),('ret_k','return_calendar'),
                       ('dd','drawdown_mean17'),('wr_t','win_mean_active'),
                       ('expo','exposure_mean17'),('tpy_k','trades_calendar')]:
        if abs(float(rows[0][strat+'_'+column])-values[key])>1e-8:
            raise ValueError('Recorded calendar aggregate mismatch '+strat+'_'+column)


def run(output,opened122=False):
    authorize(opened122)  # must precede ALL numbered metadata/path reads
    row=opening_row(opened122);reads=[]
    mk=load_market(opened122,reads);rate=load_dissertation_rate(opened122)
    evidence={'opening':122,'names':[S3,S4],'last':str(END.date()),
              'tolerance':TOL,'reads':reads,'strategies':{}}
    for strat in ('S3','S4'):
        q,path=read_saved(strat,opened122,reads)
        result=simulate(mk,strat);ours=as_frame(result,17/3)
        ours=ours[(ours.date>=START)&(ours.date<=END)].copy()
        a=evaluate(ours,rate,strat);b=evaluate(q,rate,strat)
        assert_aggregate_match(a,b)
        compare_recorded(row,a,strat,opened122)
        ev={'max_diff':compare(result,q),'aggregate_independent':a,
            'aggregate_saved':b,'leverage_max':result['leverage_max'],
            'reference_bounded_rows_sha256':hashlib.sha256(pd.util.hash_pandas_object(q,index=False).values.tobytes()).hexdigest(),
            'weight_reconstruction':'independent state/17, P plus execution shift checked',
            'future_corruption':{}}
        for text in ('2023-06-01','2024-06-03'):
            cutoff=np.datetime64(text);bad=simulate(perturb(mk,cutoff),strat)
            use=(result['dates']>=np.datetime64(START,'D'))&(result['dates']<=cutoff)
            diff={key:float(np.max(abs(result[key][use].astype(float)-bad[key][use].astype(float))))
                  for key in ('P','G','Gn','C','E','M')}
            before=result['grid']//64<=cutoff.astype(int)
            diff['weights']=float(np.max(abs(result['weights'][before]-bad['weights'][before])))
            if max(diff.values())>TOL:raise ValueError('Future corruption '+str(diff))
            ev['future_corruption'][text]=diff
        evidence['strategies'][strat]=ev
    evidence['pair_mean17']=max(evidence['strategies'][s]['aggregate_independent']['measure_mean17'] for s in ('S3','S4'))
    evidence['pair_active']=max(evidence['strategies'][s]['aggregate_independent']['measure_active'] for s in ('S3','S4'))
    Path(output).write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in evidence.items() if k!='strategies'},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--opened122',action='store_true',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.output,a.opened122)
