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
    fresh = gone & active & p.prev
    prior = (gone & active)-p.prev
    chosen = fresh|prior
    if key!='D':
        for j in fresh:
            pos = max(np.where(fills[:,j]==1)[0])
            op = np.round(d['hour_o'][pos//9,pos%9,j],12)
            if not d['fresh'][i-1,j] or np.round(d['c'][i-1,j],12)<=op:
                chosen.discard(j)
    def valid(t,j):
        return np.isfinite(d['hour_o'][i-1,t,j]) and d['hour_k'][i-1,t,j]
    if key=='A':
        pairs = s.setdefault('pairs',{})
        for j in prior:
            if j in pairs and any(valid(t,pairs[j]) for t in range(9)):
                chosen.discard(j)
        for j in list(pairs):
            if j not in chosen or j in fresh:
                del pairs[j]
    elif key=='B':
        for j in p.prev:
            held_on = d['hour_k'][i-2,-1,j]
            for t in range(9):
                if valid(t,j) and not held_on:
                    chosen -= prior
                held_on = d['hour_k'][i-1,t,j]
    elif key in 'CF':
        count = sum(key=='F' or valid(8,j) for j in p.base)
        for j in sorted(prior):
            if len(chosen)+count<=3:
                break
            chosen.remove(j)
    for j in gone:
        if j in chosen:
            why[j] = 3 if j in fresh else 2
        else:
            why[j] = 1 if j in fresh else 5 if j in prior else 4
    if p.meeting or gone-chosen:
        final = chosen|(p.base&active)
        order = p.first + sorted(p.base-set(p.first))
        for j in order:
            if len(final)<3 and j in p.base:
                final.add(j)
        if key=='A':
            missed = p.base-final-set(pairs.values())
            pairs.update(zip(sorted(chosen&fresh),sorted(missed)))
        return final
    if gone:
        return old
