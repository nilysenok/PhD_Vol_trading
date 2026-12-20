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
        s.clear()
        return p.base
    from daily3 import view
    prior = view(d,i-1).first
    top = p.first[:3]
    for j in list(s):
        if j not in top:
            del s[j]
    new = set(top)&set(prior[3:])
    if key in 'BI':
        new &= set(top[1:])
    for j in new:
        s[j],why[j] = i,1
    if key=='D':
        return pick(p) if new&p.passed else None
    if not top or top[0] not in p.passed:
        return
    j = top[0]
    if key in 'AG':
        on = d['hour_k'][i-2,8,j]
        edge = False
        for v in d['hour_k'][i-1,:,j]:
            if v and not on:
                edge = True
            on = v
        if not on or not edge:
            return
        if key=='A' and (len(prior)<4 or prior[3]!=j):
            return
    if key in 'BI' and j not in s:
        return
    take_two = key in 'CFJ'
    chosen = top[:2] if take_two else [j]
    if take_two:
        if len(chosen)<2 or chosen[1] not in p.passed:
            return
        times = [s.get(x) for x in chosen]
        if key!='F' and (None in times or key=='C' and times[0]==times[1]):
            return
    for x in chosen:
        s.pop(x,None)
        why[x] = 2
    if key=='I':
        return pick(p)
    order = p.first+sorted(old-set(p.first))
    chosen.extend([x for x in order if x in old and x not in chosen])
    return set(chosen[:3])
