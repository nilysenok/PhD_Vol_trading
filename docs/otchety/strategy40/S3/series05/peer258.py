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
        if len(p.base)==3:
            batch = [j for j in p.first if j in p.passed-p.base][:3]
            s.update(origin=[v for v in p.first if v in p.base],ranks=p.x,
                     group=set(batch),birth={})
            why[batch] = 1
            if key=='J':
                s['pair'] = p.base
        return p.base
    if not s:
        return
    order = p.first+sorted(old-set(p.first))
    if key in ('B','I','F') and 'remove' not in s:
        lost = old-set(p.first[:3])
        if old.issubset(p.first) and len(lost)>=2:
            why[list(lost)] = 2
            s['remove'] = max(lost,key=order.index)
        return
    k = d['hour_k']
    series = k[i-1]
    prior = np.concatenate((k[i-2,-1:],series[:-1]))
    for u,v in np.argwhere(series&~prior):
        if key=='B' and any(series[u,x] and not prior[u,x] for x in old):
            s['birth'].pop(v,None)
        else:
            s['birth'][v] = i*9+u
    if key=='C' and 'pair' not in s:
        for a in range(2):
            j,l = s['origin'][a:a+2]
            if {j,l}.issubset(p.first) and s['ranks'][j]>s['ranks'][l] and p.x[j]<p.x[l]:
                s['pair'] = {j,l}
                why[[j,l]] = 2
                break
        return
    if key in ('C','J'):
        exits = [(u,v) for u,v in np.argwhere(fills[-9:]<0) if v in s['pair']]
        if not exits:
            return
        drop = min(exits)[1]
    elif key in ('B','F','I'):
        drop = s['remove']
    else:
        drop = max(old,key=order.index)
    offers = [v for v in p.first if v not in old and v in p.active&p.passed
              and v in s['birth'] and (v in s['group'] or key in ('E','F','G'))]
    if not offers or len(offers)==1 and key in ('A','D','G'):
        if key in ('C','J'):
            why[drop] = 5
            s.clear()
        return
    buy = offers[0] if key=='D' else min(offers,key=lambda v:(s['birth'][v],v))
    why[drop],why[buy] = 4,3
    s.clear()
    return (old-{drop})|{buy}
