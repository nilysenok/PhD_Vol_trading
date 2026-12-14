"""Independent mature same-target revision triples, K201–203."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked186',Path(__file__).with_name('krugi186_188.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
metrics=old.metrics;core=old.core;ROOT=old.ROOT;DATA=old.DATA;BASE=old.BASE
RULES={n:('P5','P22','P63') for n in (198,199,200)}
metrics.old.RULES.update(RULES)


def triples(sources):
    joined=None
    for h in (1,5,22):
        p=sources[h][['ticker','tp','date','rv',BASE]].copy()
        assert not p.duplicated(['ticker','tp']).any()
        p=p.rename(columns={'date':f'd{h}','rv':f'r{h}',BASE:f'f{h}'})
        joined=p if joined is None else joined.merge(p,on=['ticker','tp'],how='inner',validate='one_to_one')
    assert (joined.d22.lt(joined.d5)&joined.d5.lt(joined.d1)&joined.d1.lt(joined.tp)).all()
    np.testing.assert_array_equal(joined.r1,joined.r5);np.testing.assert_array_equal(joined.r1,joined.r22)
    assert np.isfinite(joined[['f1','f5','f22','r1']]).all().all()
    assert joined[['f1','f5','f22','r1']].gt(0).all().all()
    joined['a']=np.clip(np.log(joined.f5/joined.f22),-2,2)
    joined['b']=np.clip(np.log(joined.f1/joined.f5),-2,2)
    joined['e']=np.clip(np.log(joined.r1/joined.f1),-2,2)
    return joined.sort_values(['ticker','tp']).reset_index(drop=True)


def features(history,query,n):
    a,b,e=history.a.to_numpy(),history.b.to_numpy(),history.e.to_numpy()
    if n==198:v=np.column_stack([a,b,e])
    elif n==199:v=np.column_stack([a*b,a*e,b*e])
    elif n==200:v=np.column_stack([a*a,b*b,e*e])
    else:raise ValueError(n)
    result=np.zeros((len(query),3))
    for ticker,ix in query.groupby('ticker',sort=False).indices.items():
        rows=np.flatnonzero(history.ticker.to_numpy()==ticker)
        rows=rows[np.argsort(history.tp.to_numpy()[rows],kind='stable')]
        if not len(rows):continue
        means=pd.DataFrame(v[rows]).rolling(22,min_periods=1).mean().to_numpy()
        end=np.searchsorted(history.tp.to_numpy()[rows],query.iloc[ix].date.to_numpy(),side='left')
        result[ix]=np.vstack([np.zeros((1,3)),means])[end]
    return result


@lru_cache(None)
def history(period):
    return triples({h:metrics.prior(period,h)['P22'] for h in (1,5,22)})


def forecasts(period,h,n):
    base=metrics.prior(period,h)['P22'];x=features(history(period),base,n);out={}
    for rule in RULES[n]:
        p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
        p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
        p[f'H{n}_{rule}']=old.forecast(p,B);out[rule]=p
    return out


def audit(n,benchmarks=True):
    metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
    metrics.old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='*',type=int,choices=RULES)
    parser.add_argument('--no-benchmarks',action='store_true');args=parser.parse_args()
    for n in args.n or RULES:audit(n,not args.no_benchmarks)
