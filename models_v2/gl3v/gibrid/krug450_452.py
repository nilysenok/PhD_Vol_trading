"""Calendar hazard before the first observable announcement of a year."""
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug447_449 import phase,streams,warmup,source,projected,regress,run,K


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_notice447.py',
                    'tests/gl3v_gibrid/test_first450.py'],check=True)


def risk(p,e,start,n):
    stocks = pd.Index(sorted(p.ticker.unique()))
    if len(stocks)!=17:
        raise ValueError('Вселенная')
    first = e.groupby(['ticker',e.known.dt.year]).known.min()
    day = phase(p.date)
    due = phase(p.PF)
    x = np.zeros(len(p))
    for yr,idx in p.groupby(p.date.dt.year).indices.items():
        if yr<=start or yr>=2026:
            continue
        keys = pd.MultiIndex.from_product([stocks,range(start,yr)])
        d = first.reindex(keys)
        prev = phase(d.fillna(pd.Timestamp('2000-01-01')))
        prev[d.isna().to_numpy()] = 1000
        prev = prev.reshape(17,-1)
        for ticker,loc in p.iloc[idx].groupby('ticker').indices.items():
            pos = idx[loc]
            ok = p.PF.iloc[pos].dt.year.eq(yr)
            current = first.get((ticker,yr),pd.NaT)
            if pd.notna(current):
                ok &= p.date.iloc[pos]<current
            pos = pos[ok.to_numpy()]
            if not len(pos):
                continue
            live = prev[None,:,:]>day[pos,None,None]
            m = (7-abs(prev[None,:,:]-due[pos,None,None])).clip(min=0)*live
            i = stocks.get_loc(ticker)
            own = m[:,i].sum(1)/7
            num = live[:,i].sum(1)
            total = m.sum((1,2))/7
            count = live.sum((1,2))
            if n==450:
                x[pos] = total/(count+1)
            elif n==451:
                x[pos] = own/(num+1)
            elif n==452:
                other = (total-own)/(count-num+1)
                x[pos] = (own+other)/(num+1)
            else:
                raise ValueError(n)
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    keys = projected(period,h)
    x = np.column_stack([risk(keys,e,start,n) for e,start in streams(period)])
    return regress(p,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'первая публикация после full и 2019')
