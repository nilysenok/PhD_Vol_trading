"""One matched replacement per opening date and method."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES,cap
from .daily import lag
from .rules126 import flags
from rules81 import SECTORS
from rules89 import PAIRS,GROUPS,balance
FILES=('auction.py','rules126.py','../rules81.py','../rules89.py')


def streak(x):
    v=np.stack([lag(x,k) for k in (1,2,3)])
    return np.where(np.isfinite(v).all(0),(v<0).cumprod(0).sum(0),np.nan)


def rules(p):
    y,z,u=flags(p)
    g=u.shock/np.where(u.scale>0,u.scale,np.nan)
    f=p.close[:,:,1]
    pool=(g<0)&(g>=-2)&np.isfinite(f)
    h=p.close[:,:,51]
    run=streak(np.log(h/lag(h)))
    liq=np.log(cap(p,0))
    n=np.cumsum(y|z,axis=0)
    count=lag(n)-lag(n,21)
    sectors=np.full(17,-1)
    for i,group in enumerate(SECTORS):
        sectors[[NAMES.index(t) for t in group.split()]]=i
    out={}
    p.delta={}
    for (k,key),factor,scale in zip(GROUPS,[g,liq,count],[3,np.log(2),2]):
        a=np.zeros_like(z)
        b=a.copy()
        delta=np.zeros(len(z))
        for d in np.flatnonzero(z.any(1)):
            j=np.where(z[d],g[d],np.inf).argmin()
            common={'A':run[d]==run[d,j],'B':f[d]<u.anchor[d],
                    'C':(sectors==sectors[j])&(sectors>=0)}[k]
            gap=(factor[d,j]-factor[d])/scale
            use=pool[d]&common&(abs(gap)<=1)
            if use.any():
                t=np.where(use,abs(gap),np.inf).argmin()
                a[d,j]=b[d,t]=True
                delta[d]=gap[t]
        p.delta[k]=delta[p.first:]
        for name,accepted in [(k,a),(key,b)]:
            out[name]=replace(u,entry=2,signal=a|b,accept=accepted,budget='pool')
    return out
