"""Поправка весов по состоянию конкретного инструмента."""
import numpy as np
import pandas as pd

from .krug150_152 import K,sums
from .krug159_161 import source,warmup,run


def conditional(p,n):
    group = {228:p.state&1,229:p.state&2,230:p.state}[n]
    q = p.assign(Sgroup=group)
    a = q.C*q.M*(q.f_harj-q.L)/q.H152_P22
    terms = dict(g=a*((q.rv/q.H152_P22).clip(1/8,8)-1),H=a*a)
    g,H = sums(q,terms,('Sgroup',))
    gi,hi = sums(q,terms,('ticker','Sgroup'))
    d = g/(17+H)
    for k in K:
        u = (gi+k*d)/(k+hi)
        w = (q.w+u).clip(0,1)
        f = (q.M*((1-w)*q.L+w*q.f_harj)+q.D)*q.C
        yield f'P{k}',q.assign(deltaM=d,deltaI=u,Wnew=w,**{f'H{n}_P{k}':f})


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return dict(conditional(p,n))


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'веса внутри состояния, идея после full и 2019')
