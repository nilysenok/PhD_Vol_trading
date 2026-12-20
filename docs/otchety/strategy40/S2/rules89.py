"""Simultaneous observable substitutes for the worst shock."""
import numpy as np
from book import Rule,shock
GROUPS=list(zip('ABC','XYZ'))
PAIRS=[(k,v,0.) for k,v in GROUPS]


def choose(z,sign,feature,width):
    left=np.zeros(z.shape,bool)
    right=left.copy()
    delta=np.zeros(len(z))
    for i in np.flatnonzero((z < -2).any(1)):
        j=np.nanargmin(z[i])
        use=(z[i]>=-2)&(z[i]<0)&(np.sign(sign[i])==np.sign(sign[i,j]))
        gap=(feature[i,j]-feature[i])/width
        choices=np.where(use,abs(gap),np.inf)
        h=choices.argmin()
        if choices[h]<=1:
            left[i,j]=right[i,h]=True
            delta[i]=gap[h]
    return left,right,delta


def rules(p):
    ref,c=p.close[:,:,1],p.close[:,:,3]
    full=p.present[:,:,1:4].all(2)&np.isfinite(p.market[:,1:4,0]).all(1)[:,None]
    x,s,e=shock(ref,np.where(full,c,np.nan))
    u=np.log(ref/p.open[:,:,1])
    m=np.log(p.market[:,1,3]/p.market[:,1,0])[:,None]
    phase=np.log(c/p.close[:,:,2])
    z=x/np.where(s>0,s,np.nan)
    p.delta={}
    out={}
    inputs=((u,np.log(np.where(s>0,s,np.nan)),np.log(1.5)),
            (phase,np.log(p.low[:,:,3]*p.volume[:,:,3]),np.log(2)),(u-m,u,.003))
    for (a,b),args in zip(GROUPS,inputs):
        l,r,p.delta[a]=choose(z,*args)
        for k,mask in zip((a,b),(l,r)):
            out[k]=Rule(ref,x,s,l|r,mask,np.full_like(x,np.inf),c,4,10,budget='pool')
    return out


def balance(p,arr):
    result={}
    for k,b in GROUPS:
        both=(arr[k]['q']>0).any(1)&(arr[b]['q']>0).any(1)
        result[k]=[]
        for sl in (slice(None,p.split),slice(p.split,None)):
            x=p.delta[k][p.first:][sl][both[sl]]
            result[k].append(dict(n=len(x),bias=x.mean() if len(x) else 0))
    return result
