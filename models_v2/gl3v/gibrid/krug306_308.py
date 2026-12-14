"""Поправка по переходу из уже известного состояния h1."""
import numpy as np
import pandas as pd
from .krug150_152 import K,sums
from .krug159_161 import source,warmup,run
from .krug186_188 import apply


from .krug303_305 import transition


def estimates(q,key):
    terms = dict(v=(q.rv/q.H152_P22).clip(1/8,8)-1,count=1.)
    g,N = sums(q,terms,(key,))
    gi,Ni = sums(q,terms,('ticker',key))
    d = g/(17+N)
    return {k:(gi+k*d)/(k+Ni) for k in K},Ni


def contrast(q):
    u,c = estimates(q,'Sgroup')
    r,_ = estimates(q,'state')
    for k in K:
        b = (np.log1p(u[k])-np.log1p(r[k])).clip(-np.log(2),np.log(2))
        b[(q.Sgroup>=32)|(c==0)] = 0.
        yield k,u[k],r[k],b


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    s = transition(p,source(period,1),{306:1,307:5,308:22}[n])
    q = p.assign(Sgroup=s)
    return {f'P{k}':q.assign(deltaI=u,refI=r,B=b,**{f'H{n}_P{k}':apply(q,b)})
            for k,u,r,b in contrast(q)}


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'контраст переходов, идея после full и 2019')
