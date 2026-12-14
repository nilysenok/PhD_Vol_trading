"""Дневной уровень из свечей с поправкой на пропуски времени."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug66_68 import DATA
from .krug87_89 import RULES
from .krug111_113 import anchor,clean,sums,source,ENDS,DIR,XG,KEY

WINDOWS = (22,63,126)
SPANS = {1:(1,5,22),5:(5,22,63),22:WINDOWS}


@lru_cache(None)
def history(period,n):
    return history_until(ENDS[period],n)


def history_until(end,n):
    raw = source(end)
    series = {}
    for ticker,frame in raw.groupby('ticker'):
        path = DIR/f'{ticker}.parquet'
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError(path)
        bars = pd.read_parquet(path,filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
               ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))],
               columns=['timestamp','open','close','high','low'])
        x = clean(bars)
        j = {120:x.r**2,121:x.sq,122:2*np.log(2)*x.sq-(2*np.log(2)-1)*x.r**2}[n]
        s = sums(j).dropna().sort_index()
        series[ticker] = (s,frame.set_index('date').rv.reindex(s.index))
    return series


def levels(j,r,h):
    u = sum(j.rolling(k).mean() for k in SPANS[h])/3
    r = r.where(np.isfinite(r)&r.ge(0))
    result = {}
    for k in WINDOWS:
        c = (r.rolling(k).sum()/j.rolling(k).sum()).shift()
        result[f'N{k}'] = u*c.where(c.gt(0))
    return pd.DataFrame(result)


def layers(base,period,h):
    values = []
    v = None
    for i,rs in RULES.items():
        for rule in rs:
            path = DATA/f'krug_{i}/H{i}_{rule}_{period}_h{h}.parquet'
            p = pd.read_parquet(path,columns=KEY+['D','V'])
            pd.testing.assert_frame_equal(p[KEY],base[KEY])
            if v is not None:
                pd.testing.assert_series_equal(v,p.V)
            v = p.V
            values.append(p.D)
    return v,np.mean(values,axis=0)


def multiplier(p,s):
    adj = np.sqrt((s/p.baseline).clip(.25,4).fillna(1))
    return (p.D+p.V*adj)/(p.D+p.V)


def calculate(base,period,h,n):
    v,d = layers(base,period,h)
    p = base.assign(P=anchor(base,period,h),V=v,D=d)
    u = pd.concat({t:levels(j,r,h) for t,(j,r) in history(period,n).items()},names=KEY)
    z = u.reindex(pd.MultiIndex.from_frame(p[KEY])).reset_index(drop=True)
    out = {}
    for rule in z:
        m = multiplier(p,z[rule])
        out[rule] = p.assign(M=m,**{f'H{n}_{rule}':m*p.P})
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(120,121,122))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'N{k}' for k in WINDOWS],calculate,'уровень из свечей, идея после full и 2019')
