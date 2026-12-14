"""Приближённое расписание с ежегодными фиксированными праздниками."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug75_77 import ENDS
from .state66 import source, state

FIXED = [(1,i) for i in range(1,9)]+[(2,23),(3,8),(5,1),(5,9),(6,12),(11,4)]
RULES = {81:['ALL','WORK','ROOT'],82:['M1','M5','M22'],83:['D1','D5','D22']}


def project(date,h):
    days = date.to_numpy(dtype='datetime64[D]')
    years = range(date.dt.year.min()-1,date.dt.year.max()+2)
    closed = np.array([f'{y}-{m:02d}-{d:02d}' for y in years for m,d in FIXED],dtype='datetime64[D]')
    q = np.busday_offset(days,h,roll='backward',holidays=closed)
    prev = np.busday_offset(q,-1,holidays=closed)
    return pd.DataFrame(dict(Q=q.astype('datetime64[ms]'),L=(q-prev).astype(int),U=np.busday_count(prev,q)-1))


def market(raw,dates,upper=False):
    frame = state(raw).sort_values('observed')
    grid = pd.MultiIndex.from_product([raw.ticker.unique(),dates.unique()],
                                      names=['ticker','date']).to_frame(index=False)
    grid = grid.sort_values('date')
    x = pd.merge_asof(grid,frame,by='ticker',left_on='date',right_on='observed',
                      direction='backward',allow_exact_matches=False)
    if x.observed.ge(x.date).any():
        raise ValueError('Время наблюдения')
    cols = ['d1','d5','d22','down']
    by = x.set_index('date')[cols].replace([np.inf,-np.inf],np.nan).groupby(level=0)
    levels = by.quantile(.75) if upper else by.median()
    return levels.where(by.count().ge(12)).fillna(dict(d1=0.,d5=0.,d22=0.,down=.5))


@lru_cache(None)
def past(period,days):
    return market(source(ENDS[period]),pd.Series(days))


def calculate(base,period,h,n):
    cal = project(base.date,h)
    if n==81:
        signals = dict(ALL=(cal.L-1)/4,WORK=cal.U,ROOT=np.sqrt(1+cal.U)-1)
    else:
        med = past(period,tuple(base.date.unique())).reindex(base.date).reset_index(drop=True)
        signals = {}
        for rule in RULES[n]:
            scale = np.exp(med['d'+rule[1:]])
            shock = (scale-1).clip(lower=0) if n==82 else scale*(2*med.down-1).clip(lower=0)
            signals[rule] = cal.U*shock
    out = {}
    for rule,x in signals.items():
        p = pd.concat([base,cal],axis=1)
        p['X'] = x.where(p.date.dt.weekday<5,0.)
        p[f'H{n}_{rule}'] = p.baseline_reference + p.baseline*p.X
        out[rule] = p
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=RULES)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,RULES[args.n],calculate,'перерывы, отбор идеи по full и 2019')
