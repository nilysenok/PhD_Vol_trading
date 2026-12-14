"""Forecast revision and subsequent news on matched target dates."""
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug411_413 import source,inputs,regress,run,warmup,K
from .g005_outputs import ROOT,write_csv


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_revision426.py'],check=True)


def paired(early,late):
    keys = ['ticker','tp','date','rv','H152_P22']
    a = early[keys].merge(late[keys],on=['ticker','tp'],validate='one_to_one',
                          suffixes=('_g','_1')).sort_values(['ticker','tp'])
    np.testing.assert_array_equal(a.rv_g,a.rv_1)
    if not ((a.date_g<a.date_1)&(a.date_1<a.tp)).all():
        raise ValueError('Хронология')
    if not (a[['rv_g','H152_P22_g','H152_P22_1']]>0).all().all():
        raise ValueError('Значения')
    return a.assign(R=np.log(a.H152_P22_1/a.H152_P22_g).clip(-2,2),
                    S=np.log(a.rv_1/a.H152_P22_1).clip(-2,2))


def innovation(r,s):
    x = np.column_stack((np.ones(len(r)),r))
    xx = (x[:,:,None]*x[:,None,:]).cumsum(0)
    xy = (x*s[:,None]).cumsum(0)
    b = np.linalg.solve(xx[:-1]+np.eye(2),xy[:-1,:,None])[:,:,0]
    return np.r_[s[0],s[1:]-(x[1:]*b).sum(1)].clip(-2,2)


def levels(a,h,n):
    series = {}
    alpha = 1/np.sqrt(1+h)
    for paper,z in a.groupby('ticker'):
        r,s = z.R.to_numpy(),z.S.to_numpy()
        if n==426:
            v = r
        elif n==427:
            v = s
        elif n==428:
            v = innovation(r,s)
        else:
            raise ValueError(n)
        u = 0.
        values = []
        for y in v:
            u = (1-alpha)*u+alpha*y
            values.append(u)
        series[paper] = pd.Series(values,index=z.tp)
    return pd.DataFrame(series).sort_index().ffill().fillna(0.)


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    a = paired(source(period,22 if h==22 else 5),source(period,1))
    tab = levels(a,h,n).reindex(columns=sorted(p.ticker.unique()),fill_value=0.)
    q,x = inputs(p,tab)
    return regress(q,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'пересмотр ожиданий после full и 2019')
    if n!=428:
        return
    def scores(i):
        d = pd.read_csv(ROOT/f'krug_{i}/REZ.csv')
        return d.assign(k=d.pravilo.str.split('_P').str[-1].astype(int)).set_index(['period','h','k']).m17
    delta = (scores(428)-scores(427)).rename('delta').reset_index()
    if len(delta)!=36 or not np.isfinite(delta.delta).all():
        raise ValueError('Охват')
    write_csv(ROOT/f'krug_{n}/CONTRAST.csv',delta,check)
