import math
import numpy as np
from daily3 import pick
from daily3 import view

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        s.clear()
        if key!='E':
            new = next((v for v in p.first if v in p.base-old-actual),None)
            if new is not None:
                s.update(who=new,anybar=False,seen=False)
                why[new] = 1
        return p.base
    if not s:
        return
    j = s['who']
    if 1 in fills[-9:,j]:
        why[j] = 2
        s.clear()
        return
    accept = True
    candidate = next((v for v in p.first if v in (p.passed&p.active)-old-actual),None)
    if key in ('A','G','F'):
        for h in range(9):
            if math.isfinite(d['hour_c'][i-1,h,j]):
                s['anybar'] = True
                if d['hour_k'][i-1,h,j]:
                    s['seen'] = True
        if j in pick(p) or j not in p.first:
            return
        accept = key=='F' or (key=='G' and not s['anybar']) or (key=='A' and not s['seen'])
    elif key in ('B','I'):
        before = d['hour_k'][i-2,8,j]
        for now in d['hour_k'][i-1,:,j]:
            if not before and now and 'price' not in s:
                prev = view(d,i-1)
                s['price'] = prev.x[j] if j in prev.first else np.inf
                why[j] = 6
            if not now and 'price' in s:
                break
            before = now
        else:
            return
        if key=='B':
            accept = candidate is not None and p.x[candidate]>s['price']
    elif key in ('J','C'):
        if not np.any(fills[-9:]==1):
            return
    s.clear()
    if key=='C':
        why[j] = 4
        return old-{j}
    if not accept or candidate is None:
        why[j] = 3
        return
    why[j],why[candidate] = 4,5
    return old-{j}|{candidate}
