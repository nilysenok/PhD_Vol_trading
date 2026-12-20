"""Only after a known early disposition may another entry be scheduled."""
from dataclasses import replace
import numpy as np
from series04.rules179 import signal
from series04.rules202 import detail,checks,power
from .rules224 import MATCH,GROUPS,PAIRS,morning,FILES as PRIOR

FILES=(*PRIOR,'rules224.py','../series04/rules202.py','../series04/rules193.py')


def assign(p,n,hit,key):
    y=p.close[:,:,45]
    dates=np.zeros(n.shape,int)
    for j in range(n.shape[1]):
        block=stop=p.first-1
        for t in np.flatnonzero(n[:-5,j]):
            if t<=block:
                continue
            if key=='A' and t<=stop and not (y[block:t,j]>=level).any():
                continue
            d=t+1
            block=stop=d+4
            if not hit[d,j]:
                continue
            dates[d,j]=224
            if y[d,j]>=p.close[d,j,0]:
                dates[d,j]=62
                if key in 'AB':
                    block=d+1
                    level=y[t-1,j]
                elif key=='C':
                    for r in (d+2,d+3):
                        if hit[r,j]:
                            dates[r,j]=54*(stop-r)+8
                            break
    return dates


def rules(p):
    d=morning(p)
    raw=signal(p)[2]
    hit=p.close[:,:,1]<p.close[:,:,0]
    out={}
    for k in 'ABCD':
        due=assign(p,raw,hit,k)
        e=due>0
        out[k]=replace(d,signal=e,accept=e,anchor=np.where(e,due,224))
    assert np.array_equal(d.signal&hit,out['D'].signal)
    return out
