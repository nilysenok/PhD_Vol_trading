"""One recipient of an index dip followed by a partial recovery."""
import numpy as np
from k12dev import past
from .rules181 import GROUPS,PAIRS,lag,week
from .rules186 import delayed
from .rules188 import matched,FILES as PRIOR

FILES=(*PRIOR,'rules188.py')


def rank(y,i,o):
    h=np.argmin(i[:-1])
    if not (i[h]<i[0] and i[h]<i[-1]):
        return None
    x=np.log(y[-1]/y[0])
    valid=(x<0)&np.isfinite(y).all(0)
    ids=np.flatnonzero(valid)
    if len(ids)<3:
        return None
    d=ids[np.argsort(x[ids],kind='stable')[(len(ids)-1)//2]]
    progress=np.log(y[-1]/y[h])-np.log(i[-1]/i[h])
    behind=(y[h+1:]/y[h:-1])<(i[h+1:]/i[h:-1])[:,None]
    smooth=(abs(np.log(o/y[:-1]))<=.01).all(0)
    def pick(value,allowed):
        mask=valid&allowed
        return np.argmin(np.where(mask,value,np.inf)) if mask.any() else -1
    return d,[pick(x,behind.sum(0)>=2),pick(progress,progress<0),pick(x,smooth)]


def rules(p):
    z,s,u=week(p)[0]
    y=p.close[:,:,45]
    i=p.market[:,45,3,None]
    r=np.log(i/lag(i))
    h=past(r,60,120,True)
    loss=((r<0)&(h>0)&(r<past(r,60,120)-h)).ravel()
    masks={k:np.zeros_like(u) for k in 'ABCDTU'}
    start=np.full(3,p.first)
    for t in range(p.first,len(y)-5):
        prices=i[t-5:t+1,0]
        if not loss[t-4:t].any() or not np.isfinite(prices).all():
            continue
        selected=rank(y[t-5:t+1],prices,p.open[t-4:t+1,:,1])
        if selected is None:
            continue
        d,js=selected
        for g,((k,b),j) in enumerate(zip(GROUPS,js)):
            if j>=0 and start[g]<=t:
                masks[k][t,j]=masks[b][t,d]=True
                start[g]=t+6
    return {k:delayed(p,z,s,e) for k,e in masks.items()}


def detail(p,b,arr,cfg):
    extra={}
    for k,d in GROUPS:
        x,y=b[k],b[d]
        changed=(x['q']>0)&(y['q']>0)&(x['j']!=y['j'])
        extra[k]=dict(**matched(p,x,y),changed=[(changed&m).sum() for m in
                      (x['day']<p.split,x['day']>=p.split)])
    return extra


def power(k,s):
    return min(s['extra'][k]['changed'])>=10
