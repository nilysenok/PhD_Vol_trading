"""One-day shock after a lagged benchmark or against rising industries."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES,past
from .daily import sources,lag
from .auction import PAIRS,GROUPS
from .rules98 import rules as original
from .rules113 import peers
from .rules104 import detail2
from rules81 import SECTORS
from rules85 import matched
FILES=('auction.py','rules98.py','rules104.py','rules113.py','../rules81.py','../rules84.py','../rules85.py')


def groups(x):
    ids=[[NAMES.index(key) for key in s.split()] for s in SECTORS]
    values=np.column_stack([np.median(x[:,g],axis=1) for g in ids])
    up=np.zeros_like(x,bool)
    for k,g in enumerate(ids):
        up[:,g]=(np.delete(values,k,axis=1)>0).all(1)[:,None]
    return np.isfinite(values).all(1)[:,None],up


def rules(p):
    u=original(p)['A']
    x=u.shock
    m,sector=peers(x)
    s=past(m,60,120,mad=True)
    full,up=groups(x)
    ok=full&u.signal&np.isfinite(sector+m+lag(m))&(s>0)&(lag(s)>0)
    tests=[abs(m)<=s/2,(lag(m) < -lag(s))&(sector<0)&(m>lag(m)),up,m < -s/2]
    return {k:replace(u,signal=ok&w,accept=ok&w,end=10) for k,w in zip('ABCD',tests)}
