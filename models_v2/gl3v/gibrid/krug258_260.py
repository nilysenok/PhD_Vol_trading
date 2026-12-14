"""Надёжность версий календаря."""
import numpy as np
import pandas as pd

from .krug159_161 import source,warmup as load_source,run,K
from .krug150_152 import sums
from .krug147_149 import warmup as load_calendar,inputs,reference


def warmup():
    load_source()
    load_calendar()


def reactions(p,j,n):
    np.testing.assert_allclose(p.D,.75*(j[0]+j[1]+j.mean(axis=0))/3,rtol=1.e-14,atol=0.)
    risk = p.M*((1-p.w)*p.L+p.w*p.f_harj)
    f = (risk.to_numpy()[:,None]+.75*j.T)*p.C.to_numpy()[:,None]
    ratio = p.rv.to_numpy()[:,None]/f
    loss = ratio-1-np.log(ratio)
    diff = np.tanh(loss-loss.mean(axis=1,keepdims=True))
    data = np.column_stack((diff,np.ones(len(p))))
    mask = np.ptp(j,axis=0)>0
    market = sums(p,data,mask=mask).T
    own = sums(p,data,('ticker',),mask).T
    S,N = market[:,:4],market[:,4:]
    u,count = own[:,:4],own[:,4:]
    prior = {258:0.,259:S/(N+17),260:(S-u)/(N-count+17)}[n]
    out = {}
    for k in K:
        v = (u+k*prior)/(count+k)
        w = np.exp(-v)*np.array([5,5,1,1])/12
        w /= w.sum(axis=1,keepdims=True)
        d = np.where(mask,.75*(w*j.T).sum(axis=1),p.D)
        pred = p.C*(risk+d)
        np.testing.assert_array_equal(pred[~mask],p.H152_P22[~mask])
        out[f'P{k}'] = p.assign(Dnew=d,**{f'cal{i}':w[:,i] for i in range(4)},
                                 **{f'H{n}_P{k}':pred})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    keys = ['ticker','date']
    pd.testing.assert_frame_equal(p[keys],reference(period,h)[keys],check_exact=True)
    return reactions(p,inputs(period,h),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'надёжность календарей, идея после full и 2019')
