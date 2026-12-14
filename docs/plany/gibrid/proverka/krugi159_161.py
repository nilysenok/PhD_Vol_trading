"""Independent K162–164 full-vector h1 features and causal ridge correction."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked153',Path(__file__).with_name('krugi153_155.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
old=a.old
RULES={n:('P5','P22','P63') for n in (159,160,161)}
UNIVERSE=tuple(sorted(['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']))
BASE='H152_P22'
old.RULES.update(RULES)


def features(h1,query,n,universe=UNIVERSE):
    p=h1[['ticker','tp']].copy()
    p['error']=np.clip(np.log(h1.rv.to_numpy(float)/h1[BASE].to_numpy(float)),-2,2)
    if p.duplicated(['ticker','tp']).any():raise ValueError('Duplicate paper in complete target-date vector')
    table=p.pivot(index='tp',columns='ticker',values='error').reindex(columns=list(universe)).sort_index()
    table=table.loc[np.isfinite(table.to_numpy()).all(axis=1)]
    # Compensated rolling means avoid subtracting long, almost equal prefixes.
    means=table.rolling(5,min_periods=1).mean().to_numpy()
    right=table.index.searchsorted(query.date,side='left')
    result=np.vstack([np.zeros((1,len(universe))),means])[right]
    own=np.array([universe.index(ticker) for ticker in query.ticker],dtype=int)
    if n==160:result=result-result.mean(axis=1,keepdims=True)
    else:
        if n==161:result=np.maximum(result,0.)
        result[np.arange(len(query)),own]=0.
    return result


def ridge(history,X,query,Q,k):
    response=np.clip(history.rv.to_numpy(float)/history[BASE].to_numpy(float),.125,8.)-1
    result=np.zeros(len(query));dimension=X.shape[1]
    for ticker,ix in query.groupby('ticker',sort=False).indices.items():
        rows=np.flatnonzero(history.ticker.to_numpy()==ticker)
        rows=rows[np.argsort(history.tp.to_numpy()[rows],kind='stable')]
        if not len(rows):continue
        tp=history.tp.to_numpy()[rows];count=np.searchsorted(tp,query.iloc[ix].date.to_numpy(),side='left')
        xx=np.concatenate([np.zeros((1,dimension,dimension)),np.cumsum(np.einsum('ni,nj->nij',X[rows],X[rows]),axis=0)])
        xy=np.vstack([np.zeros((1,dimension)),np.cumsum(X[rows]*response[rows,None],axis=0)])
        covariance=xx[count]+k*np.eye(dimension)[None,:,:]
        coefficients=np.linalg.solve(covariance,xy[count,:,None])[:,:,0]
        result[ix]=np.sum(Q[ix]*coefficients,axis=1)
    return np.clip(result,-np.log(2),np.log(2))


@lru_cache(None)
def design(period,h,n):
    base=a.prior(period,h)['P22'];h1=a.prior(period,1)['P22']
    return features(h1,base,n)


def forecasts(period,h,n):
    base=a.prior(period,h)['P22'];X=design(period,h,n);out={}
    for rule in RULES[n]:
        p=base.copy();p['B']=ridge(base,X,base,X,int(rule[1:]))
        p[f'H{n}_{rule}']=p[BASE]*np.exp(p.B);out[rule]=p
    return out


def audit(n,benchmarks=True):
    a.audit(n,predict=forecasts,rules=RULES[n],extra_columns=('B',))
    retained_baseline(n)
    old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:old.benchmark_tables(n,rule)


def retained_baseline(n):
    checked=0;columns=['ticker','date','tp','rv',BASE]
    for period in ('full','T2019','extended'):
        for h in (1,5,22):
            expected=pd.read_parquet(a.DATA/f'krug_152/{BASE}_{period}_h{h}.parquet',columns=columns)
            for rule in RULES[n]:
                saved=pd.read_parquet(a.DATA/f'krug_{n}/H{n}_{rule}_{period}_h{h}.parquet',columns=columns)
                pd.testing.assert_frame_equal(saved,expected,check_exact=True);checked+=len(saved)
    print(n,checked,'retained H152_P22 forecasts and all keys exactly unchanged PASS',flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='*',type=int,choices=RULES)
    parser.add_argument('--no-benchmarks',action='store_true');args=parser.parse_args()
    for n in args.n or RULES:audit(n,not args.no_benchmarks)


if __name__=='__main__':main()
