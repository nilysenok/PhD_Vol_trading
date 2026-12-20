"""Clock agreement, run length and data gaps."""
from dataclasses import replace
import numpy as np
from k12dev import past
from book import Rule,shock
GROUPS=[tuple('ABCDF')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    ref=p.open[:,:,1]
    a,b,c=p.close[:,:,1:4].transpose(2,0,1)
    complete=p.present[:,:,1:4].all(2)
    x,s,e=shock(ref,np.where(complete,c,np.nan))
    d=Rule(ref,x,s,e,e,np.full_like(x,np.inf),c,4,10)
    tail,q,h=shock(a,np.where(complete,c,np.nan))
    run=(a>b)&(b>c)&np.where(a<ref,e,h)&(x<0)
    broad=complete.sum(1)>=13
    idx=p.market[:,1:4,3]
    full=np.isfinite(idx).all(1)&broad
    last=np.where(np.isfinite(idx[:,2]),idx[:,2],np.where(np.isfinite(idx[:,1]),idx[:,1],idx[:,0]))
    y=x-np.log(np.where(full,idx[:,2],np.nan)/p.market[:,1,0])[:,None]
    t=past(y,60,120,mad=True)
    z=x-np.log(np.where(broad,last,np.nan)/p.market[:,1,0])[:,None]
    def relative(v):
        active=(t>0)&(x<0)&(v < -2*t)
        return replace(d,shock=v,scale=t,signal=active,accept=active)
    return dict(A=relative(y),B=replace(d,signal=run,accept=run,shock=np.where(a<ref,x,tail),
               scale=np.where(a<ref,s,q)),C=replace(d,accept=e&~full[:,None]),D=d,F=relative(z))


def calendar(p,a):
    missing=~np.isfinite(p.market[p.first:,1:4,3]).all(1)
    thin=p.present[p.first:,:,1:4].all(2).sum(1)<13
    joint=~(missing|thin)
    return dict(missing=missing.sum(),thin=thin.sum(),intersection=joint.sum(),
                comparison={k:a[k]['net'][joint].sum()/100 for k in 'AD'},
                change=(a['A']['q']!=a['F']['q']).sum())
