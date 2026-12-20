"""Path of the same five-bar shock at a fixed decision time."""
from dataclasses import replace
import numpy as np
from book import Rule,shock

PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABCD')]


def rules(p):
    ref=p.open[:,:,1]
    c=p.close[:,:,1:6]
    c1,c2,c3,c4,c5=c.transpose(2,0,1)
    x,s,e=shock(ref,np.where(np.isfinite(c).all(2),c5,np.nan))
    increments=np.diff(np.log(np.concatenate([ref[:,:,None],c],axis=2)),axis=2)
    a=(c1<c5)&(c4>c1)&(c4<ref)&(increments.argmin(2)==0)
    b=(increments[:,:,:4].max(2)<0)&(c5>c4)&(increments[:,:,:4].min(2)>.5*np.log(c4/ref))
    second=(c1<ref)&(np.maximum(c2,c3)>c1)&(c4<c1)&(c5<=c4)
    d=Rule(ref,x,s,e,e,np.full_like(x,np.inf),c5,6,12)
    return {k:replace(d,accept=e&z) for k,z in zip('ABCD',(a,b,second,e))}
