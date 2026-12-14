"""Поправка весов по состоянию конкретного инструмента."""
import numpy as np
import pandas as pd

from .krug150_152 import K,sums
from .krug159_161 import source,warmup,run


def vote(q,n):
    def loss(x):
        r = q.rv/(q.C*(q.M*x+q.D))
        return r-np.log(r)-1
    a,b = loss(q.L),loss(q.f_harj)
    z = a-b
    if n==300:
        return np.sign(z)
    if n==301:
        return np.tanh(z)
    return z/(a+b).replace(0,1)


def conditional(q,n):
    terms = dict(v=vote(q,n),count=1.)
    g,N = sums(q,terms,('state',))
    gi,Ni = sums(q,terms,('ticker','state'))
    d = g/(17+N)
    for k in K:
        u = (gi+k*d)/(k+Ni)
        w = q.w+np.maximum(u,0)*(1-q.w)+np.minimum(u,0)*q.w
        f = (q.M*((1-w)*q.L+w*q.f_harj)+q.D)*q.C
        yield f'P{k}',q.assign(deltaM=d,deltaI=u,Wnew=w,**{f'H{n}_P{k}':f})


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return dict(conditional(p,n))


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'парная потеря внутри состояния, идея после full и 2019')
