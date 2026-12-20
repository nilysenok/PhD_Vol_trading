import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        return p.base
    from daily3 import view
    last = view(d,i-1)
    inside = set(p.first[:3])&p.passed
    def admits(j):
        prior = j in last.first[:3]
        if key in 'BI':
            return prior != (j in last.passed)
        if key=='E':
            return True
        if not d['hour_k'][i-1,-1,j]:
            return False
        if key in 'AG':
            return not prior
        if key in 'CJ':
            path = [d['hour_k'][i-2,-1,j],*d['hour_k'][i-1,:,j]]
            return prior and not all(path)
        return True
    new = next((j for j in p.first if j in inside-old and admits(j)),None)
    if new is None:
        return
    if key in 'CF' and len(actual)==3:
        why[new] = 4
        return
    out = set(old)
    if len(out)>=3:
        order = list(reversed(p.first+sorted(out-set(p.first))))
        for j in order:
            if j in inside or j not in out:
                continue
            if key in 'BEI' and j not in p.base:
                continue
            if key in 'ABCDEF' and j in actual:
                continue
            out.remove(j)
            why[j] = 3 if j in actual else 2
            break
        else:
            why[new] = 4
            return
    out.add(new)
    why[new] = 1
    return out
