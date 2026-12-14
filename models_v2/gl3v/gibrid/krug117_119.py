"""Давление по трём инструментам с единой границей торгового дня."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug108_110 import anchor, daily, BARS, XG, WINDOWS, ENDS


@lru_cache(None)
def markets(period):
    result = []
    for name in ('CNYRUB_TOM','RGBI','IMOEX'):
        path = BARS.with_name(name+'.parquet')
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError('Заменён архив')
        raw = pd.read_parquet(path,columns=['begin','end','close'],
                   filters=[('begin','>=','2014-01-01'),('begin','<=',ENDS[period]+' 23:59:59')])
        d = daily(raw)
        result.append(np.log(d.r/d.e)*(1 if name=='CNYRUB_TOM' else -1))
    return result


def weight(hist,k,n):
    cols = []
    for x in hist:
        scale = np.sqrt(x.pow(2).shift(1).rolling(k).mean())
        ok = x.index.to_series().diff().dt.days.le(7)&scale.gt(0)
        cols.append((x/scale).where(ok).clip(-3,3))
    z = pd.concat(cols,axis=1,keys=['c','b','a']).dropna()
    if n==117:
        s = z.median(axis=1)
    elif n==118:
        s = z.min(axis=1).clip(lower=0)
    else:
        s = (z[['c','b']].min(axis=1)-z.a.clip(lower=0)).clip(lower=0)
    return np.exp(s/8)


def calculate(base,period,h,n):
    p = base.assign(P=anchor(base,period,h))
    out = {}
    for k in WINDOWS:
        m = p.date.map(weight(markets(period),k,n)).fillna(1.)
        out[f'N{k}'] = p.assign(M=m,**{f'H{n}_N{k}':m*p.P})
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(117,118,119))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'N{k}' for k in WINDOWS],calculate,'три рынка, идея после full и 2019')
