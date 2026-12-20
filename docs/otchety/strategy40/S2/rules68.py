"""One-sector-out and stock-out intraday reference prices."""
import numpy as np
from k12dev import NAMES,past
from market import residuals,others

SECTORS=('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM')
PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABCD')]


def coefficient(s,m):
    b=np.full_like(s,np.nan)
    for j in range(s.shape[1]):
        t=np.flatnonzero(np.isfinite(s[:,j]+m[:,j]))
        if len(t)<60:
            continue
        days=np.arange(len(s))
        left=np.searchsorted(t,days)-60
        valid=(left>=0)&(t[left.clip(min=0)]>=days-120)
        w=t[left[valid,None]+np.arange(60)]
        dm=m[w,j]
        denom=(dm*dm).sum(1)
        b[valid,j]=(s[w,j]*dm).sum(1)/np.where(denom>0,denom,np.nan)
    return b


def scores(p):
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~p.present[:,:,1:3].all(2)]=np.nan
    m=others(x,np.isfinite(x))
    s=np.full_like(x,np.nan)
    for group in SECTORS:
        ids=[NAMES.index(key) for key in group.split()]
        for j in ids:
            s[:,j]=x[:,[k for k in ids if k!=j]].mean(axis=1)
    s[~np.isfinite(x)]=np.nan
    d=past(s-m,60,120)
    b=coefficient(s,m)
    return dict(A=x-m-d,B=x-s,C=x-m-(s-b*m),D=x-m),x,s,m


def rules(p):
    values,x,s,m=scores(p)
    out=residuals(p,values,np.isfinite(x),x<0,3,9)
    out['B'].accept=out['B'].signal & (s*m>0)
    return out
