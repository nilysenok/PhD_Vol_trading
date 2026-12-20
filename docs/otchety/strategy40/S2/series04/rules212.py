"""One shock per date, simultaneous alternative name at a common limit."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from .rules187 import SETS,SECTOR
from .rules184 import source
from .rules211 import GROUPS,PAIRS,lag,common,checks,FILES as PRIOR
from .longbook import order

FILES=(*PRIOR,'rules211.py','rules187.py','rules186.py','../rules81.py')


def choose(k,z,j,size):
    sect=SECTOR[j]
    if k=='A':
        if sect<0:
            return
        alt=[v for v in SETS[sect] if v!=j]
        if np.isfinite(z[alt]).all():
            return alt[np.argmin(abs(z[alt]-np.median(z[alt])))]
        return
    ok=(z<0)&(np.arange(len(z))!=j)
    if k=='B':
        v=np.flatnonzero(ok&np.isfinite(size))
        if v.size:
            return v[np.argmax(size[v])]
    elif sect>=0:
        v=np.flatnonzero(ok&(SECTOR>=0)&(SECTOR!=sect))
        if v.size:
            return v[np.argmin(abs(z[v]-z[j]))]


def rules(p):
    z,s,u=source(p)
    size=cap(p,2)
    result={}
    p.peer={}
    for k,h in GROUPS:
        left,right=np.zeros_like(u),np.zeros_like(u)
        last=np.full(u.shape[1],-1)
        for t in np.flatnonzero(u.any(1)):
            j=np.argmin(np.where(u[t],z[t],np.inf))
            v=choose(k,z[t],j,size[t+1])
            i=t+1
            if v is None or max(last[j],last[v])>=i:
                continue
            left[i,j]=right[i,v]=True
            last[j]=last[v]=i+4
            p.peer[k,i,j]=v
            p.peer[h,i,v]=j
        for key,f in ((k,left),(h,right)):
            result[key]=replace(order(p,lag(z),lag(s),f,224,2),reference=lag(p.close[:,:,45]))
    return result


def detail(p,b,arr,cfg):
    extra={}
    for k,h in GROUPS:
        x,y=b[k],b[h]
        assert np.array_equal(x['day'],y['day']) and np.array_equal(x['limit'],y['limit'])
        assert (x['j']!=y['j']).all()
        net=arr[k]['net']-arr[h]['net']
        net[np.isin(p.days.values,np.array(['2020-03-19','2020-03-20','2020-03-24'],'datetime64[D]'))]=0
        extra[k]=dict(**common(p,x,y),march=[v.sum()/100 for v in np.split(net,[p.split])],
                      unpaired=((x['q']==0)!=(y['q']==0)).sum())
    return extra
