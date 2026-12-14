"""Один регуляризованный шаг по накопленным ошибкам."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug135_137 import DATA

RIDGE = (1,10,100)


def update(group,n):
    if not group.tp.gt(group.date).all():
        raise ValueError('Нарушена хронология')
    r = (group.rv/(group.M*group.L+group.D)).clip(1/8,8)
    s = np.log(group.L/group.f_harj).clip(-np.log(2),np.log(2))
    # В раздельной модели одновременно ненулевой только один признак.
    xs = [s] if n==138 else [s.clip(upper=0),s.clip(lower=0)]
    changes = {k:np.zeros(len(group)) for k in RIDGE}
    for x in xs:
        terms = pd.DataFrame(dict(g=(r-1)*x,h=r*x**2))
        sums = terms.groupby(group.tp,sort=True).sum().cumsum()
        positions = sums.index.searchsorted(group.date,side='left')
        g,h = np.vstack([np.zeros(2),sums.to_numpy()])[positions].T
        for k in RIDGE:
            changes[k] += x.to_numpy()*np.clip(g/(k+h),-1,1)
    return pd.DataFrame(changes,index=group.index)


def calculate(base,period,h,n):
    p = pd.read_parquet(DATA/f'krug_135/H135_E8_{period}_h{h}.parquet',
                        columns=[*base.columns,'M','D','L'])
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    if n==140:
        c = pd.concat([update(g,n) for _,g in p.groupby('ticker')]).reindex(p.index)
    else:
        c = update(p,n)
    return {f'R{k}':p.assign(Z=c[k],**{f'H{n}_R{k}':p.M*p.L*np.exp(c[k])+p.D}) for k in RIDGE}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(138,139,140))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'R{k}' for k in RIDGE],calculate,'наклон по прошлым ошибкам, идея после full и 2019')
