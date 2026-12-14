"""Доверие к индивидуальной реакции по частоте состояния."""
import numpy as np
import pandas as pd

from .krug150_152 import K,sums
from .krug159_161 import source,warmup,run


def levels(p):
    r = p.rv/(p.M*p.L+p.D)
    terms = dict(e=r.clip(1/8,8),count=1.)
    e,c = sums(p,terms)
    es,ns = sums(p,terms,('state',))
    ei,ni = sums(p,terms,('ticker',))
    eis,nis = sums(p,terms,('ticker','state'))
    G = (170+e)/(170+c)
    Gs = (17*G+es)/(17+ns)
    A = ((ei+22*G)/(ni+22))*Gs/G
    return A,(22*A+eis)/(22+nis),nis


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    A,R,nis = levels(p)
    np.testing.assert_allclose(np.sqrt(R),p.C,rtol=1.e-14)
    result = {}
    for m in K:
        z = {219:(nis>=m).astype(float),220:np.minimum(nis/m,1),221:nis/(nis+m)}[n]
        Cnew = np.exp(((1-z)*np.log(A)+z*np.log(R))/2)
        f = (p.M*((1-p.w)*p.L+p.w*p.f_harj)+p.D)*Cnew
        result[f'P{m}'] = p.assign(A=A,R=R,nis=nis,z=z,Cnew=Cnew,**{f'H{n}_P{m}':f})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'частота состояний, идея после full и 2019')
