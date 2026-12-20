"""Last-hour recovery before the initial evening order."""
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from .night import events,starts,books
from .rules142 import others,GROUPS,PAIRS,detail2,checks,power
FILES=('rules142.py','../rules81.py')


def background(r,ix):
    n=others(np.isfinite(r))
    up=others(r>0)
    peers=np.full_like(r,np.nan)
    for sector in SECTORS:
        ids=[NAMES.index(key) for key in sector.split()]
        for j in ids:
            peers[:,j]=r[:,[a for a in ids if a!=j]].mean(axis=1)
    return (n>=12)&np.isfinite(peers+ix),[ix>0,2*up>n,(peers>0)&(ix<=0)]


def rules(p):
    z,s,e=events(p)[0]
    ok,m=background(np.log(p.close[:,:,45]/p.close[:,:,39]),
                    np.log(p.market[:,45,3,None]/p.market[:,39,3,None]))
    return books(p,z,s,starts(p,e)&ok,m)
