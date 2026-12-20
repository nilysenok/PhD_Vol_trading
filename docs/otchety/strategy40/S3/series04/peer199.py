import math
import numpy as np
from daily3 import pick
from daily3 import view
from peer190 import review as review190
LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key=='D':
        return review190(d,p,key,s,old,held,fills,why)
    ready={j for j in range(len(held[-1])) if d['hour_k'][i-1,-1,j]}
    if p.meeting:
        removed=sorted((old&p.prev&actual&ready)-p.base)
        new=sorted(p.base-p.prev-actual)
        s.clear()
        for pos,j in enumerate(removed):
            s[j]=(i,new[pos] if pos<len(new) else None)
            why[j]=1
        return p.base
    if old-p.base:
        if (old-p.base)-ready or (p.base-old)&ready:
            s.clear()
            return p.base
        return None
    choose=None
    for j,(since,mate) in sorted(s.items()):
        if not np.any(fills[since*9:,j]==-1):
            continue
        def mark(day,name):
            return np.round(d['hour_c'][day,8,name],12)
        trigger=False
        if key=='A':
            prices=[mark(q,j) for q in range(since-1,i-1) if math.isfinite(mark(q,j))]
            trigger=bool(prices) and mark(i-1,j)>max(prices)
        if key=='B':
            before=view(d,i-1).first
            trigger=j in before[3:] and j in p.first[:3]
        if key=='E':
            trigger=True
        if key in 'CF' and mate is not None and 1 in fills[since*9:,mate]:
            def price(day):
                return np.round(mark(day,j)/mark(day,mate),12)
            trigger=key=='F' or (price(i-1)>price(since-1) and price(i-2)<=price(since-1))
        if trigger:
            del s[j]
            why[j]=2
            if j in ready and choose is None:
                choose=j
    proposed=p.base.copy()
    if choose is not None and len(actual)<3:
        vacant=proposed-ready-actual
        if len(proposed)==3:
            if not vacant:
                return None
            proposed.remove(max(vacant))
        proposed.add(choose)
        why[choose]=3
        s.clear()
        return proposed
