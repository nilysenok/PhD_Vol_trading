"""Tail protection at market regime change, exit cost and sector collision."""
import numpy as np
from dataclasses import replace
from k12dev import NAMES,cap
from book import Rule,shock
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']
SECTORS=('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM')


def divide(e):
    w=np.ones(e.shape)
    for sector in SECTORS:
        ids=[NAMES.index(j) for j in sector.split()]
        w[:,ids]=1/e[:,ids].sum(1,keepdims=True).clip(min=1)
    return w


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,3]
    full=p.present[:,:,1:4].all(2)&np.isfinite(p.market[:,1:4,0]).all(1)[:,None]
    x,s,e=shock(ref,np.where(full,c,np.nan))
    d=Rule(ref,x,s,e,e,np.full_like(c,np.inf),c,4,19)
    w=np.nan_to_num(np.minimum(1,cap(p,19)/cap(p,4)))
    return dict(A=replace(d,exit='cross'),B=replace(d,accept=e&(w>0),weight=w),
                C=replace(d,weight=divide(e)),D=d)
