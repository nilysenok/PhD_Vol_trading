"""Past volume by session, with four complete sector groups."""
import numpy as np
from k12dev import NAMES,past
from book import Rule
from rules81 import SECTORS
from .daily import sources,lag,gap as detail2
FILES=('../rules81.py',)
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def activity(p,t):
    slots=slice(t,t+6)
    turnover=(p.volume[:,:,slots]*p.low[:,:,slots]).sum(2)
    turnover[~p.present[:,:,slots].all(2)]=np.nan
    return lag(turnover/past(turnover,20,40))


def rules(p):
    z=sources(p)
    u,v=activity(p,1),activity(p,46)
    a,b,c=(lag(p.close[:,:,i]) for i in [6,45,51])
    groups=np.column_stack([np.median(z['x'][:,[NAMES.index(t) for t in s.split()]],axis=1)
                            for s in SECTORS])
    valid=np.isfinite(u+v+a+b+c)&np.isfinite(groups).all(1)[:,None]
    event=z['base']&z['own']&valid
    tests=((v>1)&(c<b),(a<lag(c))&(v<u),
           (v>=.5)&(v<=1.5)&((groups<0).sum(1)>=3)[:,None],valid)
    return {k:Rule(c,z['x'],z['s'],event,event&w,np.full_like(c,np.inf),c,1,10)
            for k,w in zip('ABCD',tests)}
