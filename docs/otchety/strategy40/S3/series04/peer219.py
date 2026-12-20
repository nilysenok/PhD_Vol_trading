import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key=='D':
        return p.base if p.meeting else None
    def mark(z,q):
        return round(d['hour_c'][z//9,z%9,q],12)
    def price(q):
        return next((mark(z,q) for z in range(i*9-1,-1,-1) if math.isfinite(mark(z,q))),math.nan)
    if p.meeting:
        s.clear()
        departed=(old&actual)-p.base
        available=p.base-old-actual
        if not departed or not available:
            return p.base
        a,b=min(departed),min(available)
        buy=next(z for z in range(9*i-1,-1,-1) if fills[z,a]==1)
        s.update(seller=a,buyer=b,begin=buy,level=price(b),sold=None)
        why[a]=1
        why[b]=2
        return p.base-{b}
    if 'seller' not in s:
        return None
    a,b=s['seller'],s['buyer']
    today=False
    if s['sold'] is None:
        for z in range(9*i-9,9*i):
            if fills[z,a]<0:
                today=True
                s['sold']=z
                break
    if s['sold'] is None and key!='E':
        return None
    def enabled(z,j):
        return d['hour_k'][z//9,z%9,j]
    def newly(j):
        if not enabled(9*i-1,j):
            return False
        return any(not enabled(z,j) for z in range(9*i-2,s['sold']-2,-1))
    target=b
    if key=='B':
        ready=False
        if today and enabled(9*i-1,b) and math.isfinite(s['level']):
            v=[mark(z,b) for z in range(s['begin'],s['sold']) if math.isfinite(mark(z,b))]
            ready=bool(v) and all(x<price(b) for x in v)
        if not ready and not newly(b):
            why[b]=4
            return None
    if key=='C' and price(b)<s['level']:
        target=next((q for q in p.first if q in p.passed-p.base-actual and newly(q)),b)
    elif key=='F':
        target=next((q for q in p.first if q in p.passed-old-actual and enabled(9*i-1,q)),None)
    s.clear()
    if target is None:
        why[b]=4
        return None
    why[target]=3 if target==b else 5
    return old|{target}
