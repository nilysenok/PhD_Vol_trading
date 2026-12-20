import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        s.clear()
        drop=p.prev-p.base
        add=p.base-p.prev
        if (len(actual)==2 and len(drop)==len(add)==1 and old==p.prev
                and actual==p.prev&p.base):
            u,v=next(iter(drop)),next(iter(add))
            why[u]=1
            why[v]=2
            if key!='D':
                s['pending']=(u,v,actual,actual.copy())
                return p.prev if key in 'CF' else actual
        return p.base
    if 'pending' in s:
        u,v,original,retained=s['pending']
        for q in original:
            if -1 in fills[-9:,q]:
                retained.discard(q)
        def switched(q):
            prior=d['hour_k'][i-2,8,q]
            for now in d['hour_k'][i-1,:,q]:
                if now and not prior:
                    return True
                prior=now
            return False
        if key=='B':
            ok=all(not d['hour_k'][i-1,r,u] and math.isfinite(d['hour_o'][i-1,r,u]) for r in range(9))
        else:
            ok=switched(v)
            if key=='A':
                ok=ok and not any(switched(other) for other in original)
            if key=='C':
                ok=ok and bool(retained)
        if ok:
            s.clear()
            why[v]=3
            return p.base
