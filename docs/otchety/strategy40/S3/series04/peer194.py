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
    if key=='A' and len(actual)==3 and actual.issuperset(old):
        chosen.difference_update(prior)
    if key=='E' and len(old)==3:
        chosen = fresh
    if key=='B':
        owners=s.setdefault('owners',{})
        purchased=any(1 in fills[-9:,j] for j in p.prev)
        for j in list(owners):
            if j not in prior:
                del owners[j]
            elif purchased:
                chosen.remove(j)
                del owners[j]
        names = [u for u in sorted(old&p.prev) if u not in owners.values() and not held[-9:,u].any()]
        owners.update(zip(sorted(chosen-set(owners)),names))
    if key in 'CF':
        history = s.setdefault('missed',{})
        for j in fresh:
            history[j]={}
        for owner in prior:
            queue = history[owner]
            for j in sorted(p.prev-old if key=='C' else p.prev):
                prev = d['hour_k'][i-2,8,j]
                for t,k in enumerate(d['hour_k'][i-1,:,j]):
                    if k and not prev and math.isfinite(d['hour_o'][i-1,t,j]):
                        queue.setdefault(j,(i-1)*9+t)
                    prev=k
            if len(queue)>1:
                chosen.discard(owner)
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
