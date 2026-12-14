"""Длительность, пик и накопленная премия прошлых дней."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug99_101 import closes, WINDOWS, pooled, project, schedule, load_facts

LENGTH = (5,22,63)


def factors(index,n):
    levels = [index/index.shift(1).rolling(k).median() for k in WINDOWS]
    a = np.exp(np.mean(np.log(np.array(levels)),axis=0))
    a = pd.Series(a,index=index.index)
    m = a.clip(lower=1)
    result = {}
    for k in LENGTH:
        if n==102:
            f = a.gt(1).astype(float).where(a.notna()).rolling(k).mean()
            value = m**(2+2*f)
        elif n==103:
            value = (m*m.rolling(k).max())**2
        else:
            c = (m*m-1).rolling(k).mean()
            value = m*m*(1+c)
        result[f'N{k}'] = value
    return pd.DataFrame(result)


def previous(index,dates,n):
    ref = factors(index,n)
    i = ref.index.searchsorted(dates,side='left')
    last = pd.Series(pd.DatetimeIndex([pd.NaT]).append(ref.index)[i])
    if last.ge(dates).any():
        raise ValueError('Нарушена дата')
    result = ref.reindex(last).reset_index(drop=True)
    result.loc[(dates-last).dt.days.gt(7)] = 1.
    return last,result.fillna(1.)


def calculate(base,period,h,n):
    p = pooled(period,h)
    pd.testing.assert_frame_equal(base,p[base.columns],check_exact=True)
    cal = schedule(p[['ticker','date']],h,'PUBLIC',load_facts())
    active = project(p.date,h).U.gt(0)&p.date.dt.weekday.lt(5)&~cal.special
    last,weights = previous(closes(period),p.date,n)
    output = {}
    for rule in weights:
        m = weights[rule].where(active,1.)
        output[rule] = p.assign(M=m,rvi_date=last,active=active,**{f'H{n}_{rule}':m*p.P})
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(102,103,104))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'N{k}' for k in LENGTH],calculate,'накопление RVI, идея после full и 2019')
