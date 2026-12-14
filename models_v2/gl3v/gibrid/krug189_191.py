"""Индивидуальные оценки обычного уровня, частоты и тяжести недопрогноза."""
import numpy as np
import pandas as pd

from .krug150_152 import K,sums
from .krug159_161 import source,warmup
from .g005_outputs import run


def components(p,n):
    if p.duplicated(['ticker','tp']).any():
        raise ValueError('Повторы')
    y = p.rv/p.H152_P22
    j = y.gt(4).astype(float)
    if n==191:
        grouped = j.groupby(p.tp)
        j = j.where((grouped.transform('size')>=13)&(grouped.transform('sum')-j<2),0.)
    terms = dict(o=y.clip(upper=4),j=j,a=(y-4).clip(0,12)*j,count=1.)
    o,t,a,c = sums(p,terms)
    u,v,z,m = sums(p,terms,('ticker',))
    G = (o+170)/(c+170)
    P = (t+1)/(c+170)
    A = a/(t+17)
    for k in K:
        U = (u+k*G)/(m+k)
        prob = (v+k*P)/(m+k)
        V = A if n==189 else (z+k*A)/(v+k)
        yield k,U,prob,V


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return {f'P{k}':p.assign(U=u,prob=r,V=v,
            **{f'H{n}_P{k}':p.H152_P22*np.sqrt(np.clip(u+r*v,.25,4))})
            for k,u,r,v in components(p,n)}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'частота и сила промаха, идея после full и 2019')
