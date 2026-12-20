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
        return p.base
    if len(old)!=3 or s.get('end'):
        return
    u = pick(p)
    if 'pair' not in s:
        prior = view(d,i-1)
        j = next((v for v in p.first if v in u-old-actual and v not in prior.first[:3]),None)
        k = next((v for v in reversed(p.first) if v in old&p.active-u),None)
        if j is not None and k is not None and p.x[j]>p.x[k]:
            s.update(pair=(j,k),limit=d['c'][i-1,k],end=(key=='F'),paid=False,intact=True)
            why[j],why[k] = 1,2
            return old-{k}|{j}
        return
    j,k = s['pair']
    sale = False
    for v in fills[-9:,j]:
        if v>0 and not s['paid']:
            s['paid'] = True
            why[j] = 6
        if v<0 and s['paid']:
            sale = True
    if not all(d['hour_k'][i-1,:,k]):
        s['intact'] = False
    if j in p.first and j not in u and not s.get('outside'):
        s['outside'] = True
        if key in ('B','I'):
            why[j] = 5
    eligible = k in p.active&p.passed and k in p.first
    if key in ('A','G') and s['paid']:
        s['end'] = True
        return
    if key in ('D','G','A','B','I') and not s.get('outside'):
        return
    if key in ('B','I','E') and k not in u&p.active:
        return
    if key=='C' and not sale or key=='J' and not s['paid']:
        return
    s['end'] = True
    if key=='D' or (eligible and (key!='A' or s['intact']) and
                   (key!='B' or d['c'][i-1,k]>s['limit'])):
        why[k] = 3
        return old-{j}|{k}
    why[k] = 4
