"""Дневные разности и круговой бутстрап Г-006/D0, без подбора по p."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from .g005_outputs import ROOT,DATA
from .round_report import save
from . import znach
from .krug159_161 import source


@lru_cache(None)
def starts(n,length=22,b=9999):
    return np.random.Generator(np.random.PCG64(6006)).integers(
        0,n,size=(b,(n+length-1)//length),dtype=np.int64)


def bootstrap(d,length=22,b=9999):
    d = np.asarray(d,float)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError('Ряд')
    idx = starts(len(d),length,b)
    # Префиксные суммы по кольцу и последний неполный блок.
    y = np.resize(d-d.mean(),len(d)+length)
    prefix = np.r_[0.,y.cumsum()]
    steps = np.full(idx.shape[1],length)
    steps[-1] = len(d)-(len(steps)-1)*length
    null = (prefix[idx+steps]-prefix[idx]).sum(axis=1)
    count = int((np.abs(null)>=abs(d.sum())-1.e-14).sum())
    return count,(1+count)/(b+1)


def autocov(d,lag):
    z = np.asarray(d)-np.mean(d)
    for j in range(lag+1):
        g = (z[j:]*z[:len(d)-j]).sum()/len(d)
        yield j,g,g if j==0 else 2*(1-j/(lag+1))*g


def daily(p,name):
    if p.ticker.nunique()!=17 or p.duplicated(['date','ticker']).any():
        raise ValueError('Состав')
    if p.tp.max()>pd.Timestamp('2026-02-03') or not p.tp.gt(p.date).all():
        raise ValueError('Дата')
    if not p.date.dt.year.between(2017,2025).all():
        raise ValueError('Срез')
    def score(f):
        z = p.rv/f
        if not (np.isfinite(z)&z.gt(0)).all():
            raise ValueError('Шкала')
        return z-1-np.log(z)
    v = (score(p.f_harj)-score(p[name]))/(17*p.groupby('ticker').date.transform('size'))
    return v.groupby(p.date).sum().sort_index(),v.groupby(p.ticker).sum()


def analyze(n,check):
    rules = ['H152_P22'] if n==152 else [f'H{n}_P{k}' for k in (5,22,63)]
    if n!=152 and n<510:
        raise ValueError(n)
    out = ROOT/f'g006/significance/r{n}'
    out.mkdir(exist_ok=True)
    ref = pd.read_csv(ROOT/f'krug_{n}/DM_BENCHMARKS.csv')
    summaries,lags,groups = [],[],[]
    for name in rules:
        for h in (1,5,22):
            path = DATA/f'krug_{n}/{name}_full_h{h}.parquet'
            if n>=588:
                from .compact588 import read_registered
                p = read_registered(path)
            else:
                p = pd.read_parquet(path)
            keys = ['ticker','date','tp','rv','f_harj']
            pd.testing.assert_frame_equal(p[keys],source('full',h)[keys],check_exact=True)
            for period,q in [('full',p),('full_bez2022',p[p.date.dt.year!=2022])]:
                d,t = daily(q,name)
                a = d.groupby(d.index.year).sum()
                row = ref.loc[(ref.h==h)&(ref.pravilo==name)&(ref.period==period)&(ref.benchmark=='harj')]
                if len(row)!=1:
                    raise ValueError('Сравнение')
                r = row.iloc[0]
                z = znach.dm(d,h)
                for k,v in z.items():
                    np.testing.assert_allclose(v,r[k],rtol=1.e-10,atol=1.e-10)
                terms = list(autocov(d,z['lag']))
                np.testing.assert_allclose(sum(e[2] for e in terms),z['lrv'],rtol=1.e-10,atol=1.e-16)
                meta = dict(rule=name,h=h,period=period)
                count,prob = bootstrap(d)
                mass = d.abs().sum()
                summaries.append(dict(**meta,**z,holm3=r.p2_holm3_harj,holm9=r.p2_holm9,
                      exceed=count,p_boot=prob,total=d.sum(),positive_days=(d>0).mean(),
                      positive_years=(a>0).sum(),positive_tickers=(t>0).sum(),
                      max_share=d.abs().max()/mass if mass else np.nan,
                      net_of_best=d.sum()-max(0.,d.max()),lag_premium=z['lrv']-terms[0][1]))
                lags.extend(dict(**meta,j=j,gamma=g,term=v) for j,g,v in terms)
                for axis,vals in [('date',d),('ticker',t),('year',a)]:
                    np.testing.assert_allclose(vals.sum(),d.sum(),atol=1.e-14,rtol=1.e-12)
                    groups.extend(dict(**meta,axis=axis,key=str(key)[:10],delta=value) for key,value in vals.items())
    for f,items in [('summary',summaries),('lags',lags),('contributions',groups)]:
        save(out/(f+'.csv'),pd.DataFrame(items).to_csv(index=False),check)
    save(out/'registry.csv',pd.DataFrame(summaries)[['rule','h','period']].assign(
          card='D0',new_qlike=0,diagnostic='DM decomposition and circular bootstrap').to_csv(index=False),check)


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('n',type=int)
    args.add_argument('--check',action='store_true')
    a = args.parse_args()
    analyze(a.n,a.check)
