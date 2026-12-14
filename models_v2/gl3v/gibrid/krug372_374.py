"""Воздействие планов других эмитентов с учётом передачи скачков."""
from functools import lru_cache
import sys
import subprocess

import numpy as np
import pandas as pd

from .krug273_275 import source, projected, plans, flags, regress, K, run, warmup
from .krug318_320 import raw, ENDS, strength


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_peers372.py'],check=True)


@lru_cache(None)
def network(period,n):
    p = raw(ENDS[period])
    valid = np.isfinite(p.rv)&np.isfinite(p.jump)&p.date.ge('2014-01-01')
    hit = p.rv.gt(0)&p.jump.ge(p.rv/2)
    j = p.assign(J=hit.astype(float).where(valid)).pivot(index='date',columns='ticker',values='J').dropna().sort_index()
    if len(j.columns)!=17:
        raise ValueError('Состав графа')
    if n==372:
        return j.columns,None,None
    num,den = strength(j.to_numpy(dtype=np.int64),int(n==374),0)
    return j.columns,j.index,num/den


def peers(p,e,net):
    names,dates,w = net
    col = names.get_indexer(p.ticker)
    if (col<0).any():
        raise ValueError('Бумага')
    if dates is None:
        weights = np.ones((len(p),len(names)))
    else:
        pos = dates.searchsorted(p.date,side='left')-1
        weights = np.zeros((len(p),len(names)))
        ok = pos>=0
        weights[ok] = w[pos[ok],col[ok]]
    weights[np.arange(len(p)),col] = 0.
    total = weights.sum(axis=1,keepdims=True)
    weights /= np.where(total>0,total,1.)
    # Состав запросов не определяет, у каких соседей наблюдается план.
    keys = pd.MultiIndex.from_frame(p[['date','PF']])
    idx,uniq = pd.factorize(keys)
    grid = pd.DataFrame({'date':uniq.get_level_values(0),'PF':uniq.get_level_values(1)})
    grid = grid.merge(pd.DataFrame({'ticker':names}),how='cross')
    x = flags(grid,e,273).reshape(len(uniq),len(names),3)
    return np.einsum('ij,ijk->ik',weights,x[idx])


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,peers(projected(period,h),plans(),network(period,n)),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'планы других эмитентов после full и 2019')
