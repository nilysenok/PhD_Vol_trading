"""Индивидуальный масштаб дивидендного риска."""
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup as load_source,run,K
from .krug165_167 import slopes
from .krug147_149 import warmup as load_calendar,inputs,reference


def warmup():
    load_source()
    load_calendar()


def reactions(p,j,n):
    np.testing.assert_allclose(p.D,.75*(j[0]+j[1]+j.mean(axis=0))/3,rtol=1.e-14,atol=0.)
    c = (j>0).mean(axis=0)
    a = p.C*p.D/p.H152_P22
    pair = {255:(c,c==1),256:(a,a*a),257:((p.state&1)>0,(p.state&2)>0)}[n]
    basis = np.column_stack((np.ones(len(p)),*pair))
    x = a.to_numpy()[:,None]*basis
    out = {}
    for k,b in slopes(p,x):
        mult = np.exp((basis*b).sum(axis=1).clip(-np.log(2),np.log(2)))
        f = (p.M*((1-p.w)*p.L+p.w*p.f_harj)+p.D*mult)*p.C
        np.testing.assert_array_equal(f[p.D==0],p.H152_P22[p.D==0])
        out[f'P{k}'] = p.assign(agree=c,Jmul=mult,b1=b[:,0],b2=b[:,1],b3=b[:,2],
                                 x1=x[:,0],x2=x[:,1],x3=x[:,2],**{f'H{n}_P{k}':f})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    keys = ['ticker','date']
    pd.testing.assert_frame_equal(p[keys],reference(period,h)[keys],check_exact=True)
    return reactions(p,inputs(period,h),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'масштаб дивидендного риска, идея после full и 2019')
