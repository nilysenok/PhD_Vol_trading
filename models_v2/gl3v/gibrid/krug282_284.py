"""Интервалы вокруг действующего на дату прогноза плана."""
import numpy as np
import pandas as pd

from .krug273_275 import source,plans,projected,regress,run,K,warmup


def stages(p,e,n):
    z = p.reset_index(drop=True).reset_index().merge(e,on=['date','ticker'])
    d = (z.plan-z.PF).dt.days
    if n==284:
        live = (z.known<=z.PF)&(z.PF<=z.plan)
        span = (z.plan-z.known).dt.days
        step = 3*(z.PF-z.known).dt.days
        bins = [live&(step<span),live&(step>=span)&(step<2*span),live&(step>=2*span)]
    else:
        delta = d if n==282 else -d
        bins = [delta.between(a,b) for a,b in ((1,3),(4,10),(11,21))]
    x = np.zeros((len(p),3))
    for j,mask in enumerate(bins):
        x[z.loc[mask,'index'].to_numpy(dtype=int),j] = 1.
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,stages(projected(period,h),plans(),n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'стадии планов, идея после full и 2019')
