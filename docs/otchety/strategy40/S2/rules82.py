"""Liquid, uniform, complete and sector-balanced universes."""
import numpy as np
from book import Rule,shock
from k12dev import NAMES,cap
from rules81 import SECTORS
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def weights(e,l,ok):
    group=np.arange(len(NAMES))
    for g,sector in enumerate(SECTORS,1):
        for name in sector.split():
            group[NAMES.index(name)]=-g
    out={k:np.zeros(e.shape) for k in 'ABCD'}
    for i in np.flatnonzero(e.any(1)):
        js=np.flatnonzero(e[i]&(l[i]>0))
        if not len(js):
            continue
        volume=np.sqrt(l[i,js])
        out['D'][i,js]=np.minimum(1,.5*volume/volume.mean())
        out['A'][i,js]=.5
        out['B'][i,js]=.5*ok[i,js]
        mid=np.nanmedian(l[i])
        groups=np.unique(group[js])
        for g in groups:
            members=js[group[js]==g]
            tiers=l[i,members]>mid
            for t in np.unique(tiers):
                ids=members[tiers==t]
                out['C'][i,ids]=min(1,.5*len(js)/len(groups)/len(np.unique(tiers))/len(ids))
    return out


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    x,s,e=shock(ref,np.where(p.present[:,:,1:3].all(2),c,np.nan))
    ok=np.zeros(e.shape,bool)
    f=p.present[:,:,1:10].all(2)
    ok[20:]=np.lib.stride_tricks.sliding_window_view(f[:-1],20,axis=0).all(2)
    return {k:Rule(ref,x,s,e,w>0,np.full_like(x,np.inf),c,3,9,weight=w)
            for k,w in weights(e,cap(p,3),ok).items()}
