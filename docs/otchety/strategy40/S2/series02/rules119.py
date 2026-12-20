"""Common breadth and orders distributed across observation times."""
from dataclasses import replace
import numpy as np
from rules81 import divide
from .rules115 import rules as prior
from .auction import PAIRS,GROUPS,movement
FILES=('auction.py','rules115.py','../rules81.py')


def schedule(g,e):
    order=np.argsort(np.where(e,g,np.inf),axis=1,kind='stable')
    rank=order.argsort(1)
    return (rank%2==1)&e


def rules(p):
    u=prior(p)['C']
    g=u.shock
    n=np.isfinite(g).sum(1)
    ok=n>=11
    wide=(3*(g<0).sum(1)>=2*n)[:,None]
    e=u.accept&ok[:,None]
    small=np.zeros_like(e)
    for j in range(17):
        q=np.nanquantile(np.delete(g[ok],j,axis=1),.25,axis=1)
        small[ok,j]=g[ok,j]<q
    a=wide&schedule(g,e)
    d=replace(u,signal=e,accept=e)
    return dict(A=replace(d,exit='scatter',anchor=a.astype(float)),B=replace(d,accept=e&small),
                C=replace(d,weight=np.where(wide,divide(e),1.)),D=d)


def detail2(p,b,arr,cfg):
    info=movement(p,b,arr,cfg)
    ref=b['D']
    for k in 'ABC':
        rows=b[k]
        two=(rows['q']>0)&(ref['q']>0)
        info[k]['time']=((rows['buy']!=ref['buy'])&two).sum()
        info[k]['size']=((rows['debit']!=ref['debit'])&two).sum()
    return info
