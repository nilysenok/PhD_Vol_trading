"""Совместная реакция веса на три признака."""
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,run,K
from .krug165_167 import slopes


def adjust(p,n):
    a = p.C*p.M*(p.f_harj-p.L)/p.H152_P22
    pair = {237:(np.sign(a),abs(a)/(1+abs(a))),
            238:((p.state&1)>0,(p.state&2)>0),
            239:(p.D/(p.M*p.L+p.D),np.log(p.C).clip(-1,1))}[n]
    basis = np.column_stack((np.ones(len(p)),*pair))
    x = a.to_numpy()[:,None]*basis
    result = {}
    for k,b in slopes(p,x):
        w = (p.w+(basis*b).sum(axis=1)).clip(0,1)
        f = (p.M*((1-w)*p.L+w*p.f_harj)+p.D)*p.C
        result[f'P{k}'] = p.assign(Wnew=w,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                   x1=x[:,0],x2=x[:,1],x3=x[:,2],**{f'H{n}_P{k}':f})
    return result


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return adjust(p,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'наклоны весов, идея после full и 2019')
