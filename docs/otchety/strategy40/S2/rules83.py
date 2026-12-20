"""Different maturity, regime switching or veto of overlapping trades."""
import numpy as np
from k12dev import past
from book import Rule
GROUPS=[tuple('ABCDTU')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def allocations(f,r,negative):
    d=.5*f+.5*r
    return dict(A=d,B=np.where(negative,r,f)*1.,C=(r^f)*1.,D=d,T=f*1.,U=r*1.)


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    full=p.present[:,:,1:3].all(2)&np.isfinite(p.market[:,1:3,0]).all(1)[:,None]
    x=np.where(full,np.log(c/ref),np.nan)
    m=np.log(p.market[:,2,3]/p.market[:,1,0])[:,None]
    y=x-m
    s,t=(past(v,60,120,mad=True) for v in (x,y))
    ok=(s>0)&(t>0)
    f,r=ok&(x < -2*s),ok&(y < -2*t)
    return {k:Rule(ref,x,s,f|r,w>0,np.full_like(x,np.inf),r.astype(float),3,
                   19 if k=='A' else 9,'two_terms' if k=='A' else 'target',weight=w)
            for k,w in allocations(f,r,m<0).items()}


def shared(p,a,cfg):
    both=(a['T']['q']>0).any(1)&(a['U']['q']>0).any(1)
    parts=(slice(None,p.split),slice(p.split,None))
    d=a['D']['net'].sum(1)
    return dict(dates=[both[v].sum() for v in parts],
                gap={k:[(a[k]['net'].sum(1)-d)[v][both[v]].sum()/100 for v in parts] for k in 'ABC'})
