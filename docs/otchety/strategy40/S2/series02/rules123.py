"""Three sessions of synchronized closes. Only the lagging asset is traded."""
import numpy as np
from k12dev import NAMES,past,cap
from book import Rule
from .daily import lag
from .auction import PAIRS,GROUPS
from rules81 import SECTORS
FILES=('auction.py','../rules81.py')


def change(a):
    x=np.log(a/lag(a,3))
    return np.where(np.isfinite(lag(a)+lag(a,2)),x,np.nan)


def refer(x,turn):
    y=np.full_like(x,np.nan)
    z=y.copy()
    l=y.copy()
    ids=np.full(x.shape,-1,dtype=int)
    for group in SECTORS:
        members=[NAMES.index(key) for key in group.split()]
        other=np.delete(x,members,axis=1)
        n=np.isfinite(other).sum(1)
        m=np.nansum(other,axis=1)/n.clip(min=1)
        for j in members:
            y[:,j]=x[:,[k for k in members if k!=j]].mean(1)
            z[:,j]=np.where(n>=10,m,np.nan)
            amounts=np.where(np.isfinite(turn),turn,-np.inf)
            amounts[:,j]=-np.inf
            leader=amounts.argmax(1)
            l[:,j]=np.where(np.isfinite(amounts.max(1)),x[np.arange(len(x)),leader],np.nan)
            ids[:,j]=leader
    return y,z,l,ids


def rules(p):
    price=p.close[:,:,51]
    x=change(price)
    a,b,c,ids=refer(x,lag(cap(p,1),3))
    p.leader=lag(ids)
    vals=[x-v for v in [a,b,c,change(p.market[:,51,3,None])]]
    scales=[past(v,60,120,mad=True) for v in vals]
    ok=x<0
    for v,s in zip(vals,scales):
        ok&=np.isfinite(v)&(s>0)
    out={}
    for k,v,s in zip('ABCD',vals,scales):
        e=lag(ok&(v < -2*s))==1
        out[k]=Rule(lag(price),lag(v),lag(s),e,e,np.full_like(x,np.inf),lag(price),1,25)
    return out


def detail2(p,b,arr,cfg):
    v=b['C'][b['C']['q']>0]
    ids=p.leader[v['day']+p.first,v['j']].astype(int)
    counts=np.bincount(ids,minlength=17)
    return dict(counts=dict(zip(NAMES,counts)),without=v['net'][ids!=counts.argmax()].sum()/100)
