import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    active = {j for j in old&actual if d['hour_k'][i-1,-1,j]}
    gone = old-p.base
    current = set()
    mem = s.setdefault('origins',{})
    for j in gone:
        if j not in active:
            why[j]=4
            continue
        first = j in p.prev
        y = np.round(d['c'][i-1,j],12)
        if first:
            slot = next(t for t in range(i*9-1,-1,-1) if fills[t,j]==1)
            mem[j] = np.round(d['hour_o'][slot//9,slot%9,j],12),y
        paid,was = mem[j]
        allowed = (y>=was if key=='B' else (was>paid and y*2>was+paid)
                   if key=='C' else y>paid)
        if key=='D' or (allowed and d['fresh'][i-1,j]):
            current.add(j)
            why[j]=3 if first else 2
        else:
            why[j]=1 if first else 4
    denied = set()
    if key=='F':
        sold = s.setdefault('sells',set())
        if p.meeting:
            sold.clear()
        else:
            for j in p.prev:
                if -1 in fills[-9:,j]:
                    sold.add(j)
        denied = sold-actual
        why[list(denied)]=5
    if p.meeting or (key!='E' and gone-current):
        current.update(p.base&active)
        order = p.first + sorted(p.base-set(p.first))
        for j in order:
            if len(current)<3 and j in p.base-denied:
                current.add(j)
        return current
    current.update((p.base&old)-denied)
    if gone or current!=old:
        return current
