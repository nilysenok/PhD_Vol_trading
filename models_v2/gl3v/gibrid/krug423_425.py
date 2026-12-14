"""Проверка роли соседей при одинаковом собственном сигнале."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from .krug420_422 import build,raw,features,source,ENDS,warmup,K,run,regress
from .g005_outputs import ROOT,DATA,write_csv


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_network420.py',
                    'tests/gl3v_gibrid/test_controls423.py'],check=True)


def controls(w,n):
    if n==423:
        return np.zeros_like(w)
    if n==424:
        return w.swapaxes(1,2)
    if n!=425:
        raise ValueError(n)
    out = np.zeros_like(w)
    for i in range(17):
        ix = np.delete(np.arange(17),i)
        out[:,i,ix] = np.roll(w[:,i,ix],8,axis=1)
    np.testing.assert_array_equal(np.sort(out,axis=-1),np.sort(w,axis=-1))
    return out


@lru_cache(None)
def history(end,n,h):
    p = raw(end)
    rv = p[p.date.ge('2014-01-01')].pivot(index='date',columns='ticker',values='rv')
    return build(rv.sort_index(axis=1),422,h,lambda w:controls(w,n))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,history(ENDS[period],n,h))
    keys = ['ticker','date','source_date','x3']
    for k in K:
        prev = pd.read_parquet(DATA/f'krug_422/H422_P{k}_{period}_h{h}.parquet',columns=keys)
        pd.testing.assert_frame_equal(prev,q.assign(x3=x[:,2])[keys],check_exact=True)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'контроль сети после full и 2019')
    def scores(i):
        d = pd.read_csv(ROOT/f'krug_{i}/REZ.csv')
        return d.assign(k=d.pravilo.str.split('_P').str[-1].astype(int)).set_index(['period','h','k']).m17
    delta = (scores(422)-scores(n)).rename('delta').reset_index()
    if len(delta)!=36 or not np.isfinite(delta.delta).all():
        raise ValueError('Охват')
    write_csv(ROOT/f'krug_{n}/CONTRAST.csv',delta,check)
