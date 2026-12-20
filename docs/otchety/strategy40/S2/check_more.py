"""Independent signal reconstruction after the eighth triplet."""
from statistics import median
import numpy as np
from k12dev import NAMES
from check_signals import robust
from check_later import histturn


def own(p,first,end):
    x=np.log(p.close[:,:,end]/p.open[:,:,first])
    x[~np.isfinite(p.close[:,:,first:end+1]).all(2)]=np.nan
    s=robust(x)
    return x,s,(s>0)&(x < -2*s)


def verify82(p,sig):
    _,_,e=own(p,1,2)
    for k in 'ABCD':
        assert np.array_equal(e[p.first:],sig[k+'signal'])
        assert np.array_equal(sig[k+'weight']>0,sig[k+'accept'])
    sectors=['VTBR SBER','RTKM MTSS','TATN LKOH NVTK','OGKB HYDR IRAO']
    for d in np.flatnonzero(e[p.first:].any(1)):
        i=p.first+d
        l=[histturn(p,i,j,3) for j in range(len(NAMES))]
        js=[j for j in np.flatnonzero(e[i]) if l[j]]
        if not js:
            continue
        cutoff=median(z for z in l if z)
        tags={j:next((g for g in sectors if NAMES[j] in g.split()),NAMES[j]) for j in js}
        pool=sum(l[j]**.5 for j in js)
        for j in js:
            complete=np.isfinite(p.close[i-20:i,j,1:10]).all()
            sector=[h for h in js if tags[h]==tags[j]]
            tier=[l[h]>cutoff for h in sector]
            cnt=len(set(tags.values()))*len(set(tier))*tier.count(l[j]>cutoff)
            weights=(.5,.5*complete,min(1,len(js)/(2*cnt)),min(1,len(js)*l[j]**.5/(2*pool)))
            for k,w in zip('ABCD',weights):
                assert abs(sig[k+'weight'][d,j]-w)<1e-12
