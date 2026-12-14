"""Orthogonal shocks in consecutive trading sessions, both time directions."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug441_443 import aligned,project,features,source,warmup,run,K,regress
from .g005_outputs import ROOT,DATA,write_csv


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_assets441.py',
                    'tests/gl3v_gibrid/test_pairs444.py'],check=True)


def pairs(d,n):
    if not d.index.is_monotonic_increasing or not d.index.is_unique:
        raise ValueError('Хронология')
    delta = d.index.to_series().diff().dt.days
    previous = d.shift()
    x = previous if n==444 else d
    y = previous if n==445 else d
    return pd.concat([x[['U','C','B']],y.Y,x.A.rename('Ax'),y.A.rename('Ay')],
                     axis=1).loc[delta.between(1,7)]


@lru_cache(None)
def table(period,n):
    result = {}
    for ticker,d in aligned(period).items():
        z = pairs(d,n)
        result[ticker] = pd.DataFrame(project(z.to_numpy(),443),index=z.index[63:])
    return result


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = features(p,h,table(period,n))
    if n!=444:
        keys = ['ticker','date','source_date']
        for k in K:
            path = DATA/f'krug_444/H444_P{k}_{period}_h{h}.parquet'
            pd.testing.assert_frame_equal(q[keys],pd.read_parquet(path,columns=keys),check_exact=True)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'задержка передачи после full и 2019')
    if n==444:
        return
    def scores(i):
        d = pd.read_csv(ROOT/f'krug_{i}/REZ.csv')
        return d.assign(k=d.pravilo.str.split('_P').str[-1].astype(int)).set_index(['period','h','k']).m17
    delta = (scores(444)-scores(n)).rename('delta').reset_index()
    if len(delta)!=36 or not np.isfinite(delta.delta).all():
        raise ValueError('Охват')
    write_csv(ROOT/f'krug_{n}/CONTRAST.csv',delta,check)
