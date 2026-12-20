"""Tradable proxies chosen without the stock and before the loss."""
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from .longbook import GROUPS,PAIRS
from .rules181 import lag,extreme
from .rules186 import weekly,delayed,compare,FILES as PRIOR

FILES=(*PRIOR,'rules186.py','../rules81.py')
MATCH=False
SETS=[sorted(NAMES.index(h) for h in g.split()) for g in SECTORS]
SECTOR=np.array([next((i for i,g in enumerate(SETS) if j in g),-1) for j in range(len(NAMES))])


def nearest(y):
    d=np.log(y/lag(y))
    w=np.lib.stride_tricks.sliding_window_view(d,60,axis=0)
    out=np.full(y.shape,-1,int)
    for j in range(y.shape[1]):
        distances=((w-w[:,j:j+1])**2).sum(2)
        distances[:,j]=np.inf
        distances[~np.isfinite(distances)]=np.inf
        best=np.where(np.isfinite(distances.min(1)),distances.argmin(1),-1)
        out[64:,j]=best[:-5]
    return out


def proxies(x,y):
    obs=np.isfinite(x).sum(1,keepdims=True)-np.isfinite(x)
    a=np.where(obs>=12,(np.nansum(x,1,keepdims=True)-x)/obs.clip(min=1),np.nan)
    b=np.full_like(x,np.nan)
    for g in SETS:
        for j in g:
            b[:,j]=x[:,[h for h in g if h!=j]].mean(1)
    leaders=nearest(y)
    c=np.where(leaders<0,np.nan,np.take_along_axis(x,leaders,axis=1))
    return (a,b,c),leaders


def rules(p):
    x,u,e=weekly(p)
    moves,p.leaders=proxies(x,p.close[:,:,45])
    books={}
    for k,b in zip('ABCD',(*moves,u)):
        z,s,a=extreme(x-b)
        books[k]=delayed(p,z,s,e&a&(SECTOR>=0))
    return books


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr)
    for k in 'ABC':
        r=b[k][b[k]['q']>0]
        extra[k]['industries']=[r['net'][SECTOR[r['j']]==a].sum()/100 for a in range(len(SETS))]
        if k=='C':
            h=p.leaders[r['day']+p.first-1,r['j']]
            counts=np.bincount(h,minlength=len(NAMES))
            top=counts.argmax()
            extra[k].update(leader=NAMES[top],freq=counts[top],rest=r['net'][h!=top].sum()/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    v=t['industries']
    return dict(scaled=min(t['comparison'])>0,sector=sum(v)>max(v),
                leader=k!='C' or t['rest']>0)
