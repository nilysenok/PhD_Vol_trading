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
    born=s.setdefault('since',{})
    for j in range(len(held[-1])):
        if j in old:
            born.setdefault(j,(i-1)*9)
        else:
            born.pop(j,None)
    if key!='D' and fresh:
        chosen=set(prior)
        buying={j:np.flatnonzero(fills[born[j]:,j]==1)+born[j] for j in fresh}
        if key=='A':
            chosen.add(min(fresh,key=lambda j:(buying[j][-1],j)))
        if key=='B':
            for j in sorted(fresh,key=lambda j:(-buying[j][-1],j)):
                if np.count_nonzero(fills[buying[j][-1]]==1)==1:
                    chosen.add(j)
                    break
        if key=='E':
            chosen.add(min(fresh))
        if key in 'CF':
            no_repeat={j for j in fresh if len(buying[j])==1}
            if len(no_repeat)==1:
                chosen.update(no_repeat if key=='C' else {min(fresh)})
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

        return final
    if gone:
        return old
