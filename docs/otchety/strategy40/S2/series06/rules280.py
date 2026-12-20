"""Observed trading activity before the current session."""
import numpy as np
from .rules272 import (filter_first,conditions,detail as history,checks as required,power,
                       MATCH,VARIABLE,PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules272.py')


def liquidity(v,w,z):
    a,b,c=[np.zeros_like(z,bool) for _ in range(3)]
    for j in range(v.shape[1]):
        dates=np.flatnonzero(np.isfinite(v[:-1,j]))
        if len(dates)<26:
            continue
        seq=np.lib.stride_tricks.sliding_window_view(dates,26)
        seq=seq[seq[:,-1]-seq[:,0]<60]
        i=seq[:,-1]+1
        t=v[seq,j]
        m=np.median(t[:,:20],axis=1)
        r=np.median(w[seq[:,:20],j],axis=1)
        a[i,j]=(np.median(t[:,-5:],axis=1)<m)[:,None]
        b[i,j]=((t[:,-6:-1].max(1)<m)&(t[:,-1]>=m))[:,None]
        c[i,j]=((t[:,-1]>m)&(w[i-1,j]<r))[:,None]&(abs(z[i,j])>r[:,None])
    return a,b,c


def rules(p):
    z,s,_,cases=conditions(p)
    v=(p.low[:,:,1:43]*p.volume[:,:,1:43]).sum(2)
    w=abs(np.log(p.close[:,:,42]/p.open[:,:,1]))
    return filter_first(p,z,s,cases[0],liquidity(v,w,z))


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    for k,x in b.items():
        debit=x['debit'].sum()
        extra[k].update(debit=debit/100,earned_bp=x['net'].sum()*10000/max(1,debit))
    return extra


def checks(k,s):
    def better(x):
        t=s[x]['extra']
        return t[k]['debit']>0 and t[k]['earned_bp']>t['D']['earned_bp']
    return dict(**required(k,s),capacity=all(better(x) for x in ('base','m50','m100')))
