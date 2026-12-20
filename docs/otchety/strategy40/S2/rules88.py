"""One long and two conditional neutralizations using two extrema."""
import numpy as np
from k12dev import past
from book import Rule
from rules68 import coefficient
from rules72 import pairs
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def allocations(x,z,beta):
    valid=np.isfinite(z)
    rows=valid.sum(1)
    lo=np.where(valid,z,np.inf).argmin(1)
    hi=np.where(valid,z,-np.inf).argmax(1)
    event=(rows>=13)&(np.nan_to_num(z,nan=np.inf).min(1)<-1.5)&(np.nan_to_num(z,nan=-np.inf).max(1)>0)
    w={k:np.zeros_like(x) for k in 'ABCD'}
    for d in np.flatnonzero(event):
        a,b=lo[d],hi[d]
        w['D'][d,a]=1
        w['A'][d,a]=1/3<=((x[d]<0)&valid[d]).sum()/rows[d]<=2/3
        w['C'][d,[a,b]]=.5
        if z[d,b]>1.5:
            w['B'][d,[a,b]]=beta[d,[b,a]]/beta[d,[a,b]].sum()
    return w


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    full=p.present[:,:,1:3].all(2)&np.isfinite(p.market[:,1:3,0]).all(1)[:,None]
    x=np.where(full,np.log(c/ref),np.nan)
    m=np.broadcast_to(np.log(p.market[:,2,3]/p.market[:,1,0])[:,None],x.shape)
    p.beta=coefficient(x,m)
    r=np.where(p.beta>0,x-p.beta*m,np.nan)
    s=past(r,60,120,mad=True)
    w=allocations(x,r/np.where(s>0,s,np.nan),p.beta)
    return {k:Rule(ref,r,s,w['C']>0,a>0,np.full_like(x,np.inf),c,3,9,
                   'mixed' if k in 'BC' else 'target','pool',a,0 if k in 'BC' else 1)
            for k,a in w.items()}


def risk(p,books):
    detail=pairs(p,books)
    for k,b in books.items():
        f=b[b['q']>0]
        d=f['day']+p.first
        move=p.market[d,f['sell'],0]/p.market[d,f['buy'],0]-1
        exposure=f['side']*f['debit']*p.beta[d,f['j']]
        net=f['net']-exposure*np.nan_to_num(move)
        first=f['day']<p.split
        detail.setdefault(k,{}).update(missing=(~np.isfinite(move)).sum(),
            signed=[net[g].sum()/100 for g in (first,~first)],
            short_net=f['net'][f['side']<0].sum()/100)
    return detail
