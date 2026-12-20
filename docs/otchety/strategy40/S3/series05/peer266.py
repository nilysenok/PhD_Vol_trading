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
    if key=='D':
        return
    sellers = set(np.argwhere(fills[-9:]<0)[:,1])
    if sellers and not actual:
        s.clear()
        why[list(sellers)] = 1
        if key=='F':
            return pick(p)
        if key in ('A','G'):
            s.update(empty=i-1,activation={})
            return set()
        if not p.base:
            return set()
        rank = p.first+sorted(p.base-set(p.first))
        v = min(p.base,key=rank.index)
        why[v] = 2
        s.update(name=v,paid=False)
        return {v}
    if not s or key=='E':
        return
    if key in ('A','G'):
        start = s['empty']
        options = []
        for v in p.base:
            prior = d['hour_k'][i-2,8,v]
            for h,state in enumerate(d['hour_k'][i-1,:,v]):
                if state and not prior:
                    s['activation'][v] = i*9+h
                prior = state
            if v in s['activation'] and v in p.active&p.passed and v in p.first:
                if key=='G' or (d['fresh'][start,v] and d['c'][start,v]<d['c'][i-1,v]):
                    options.append((s['activation'][v],v))
        if options:
            s.clear()
            chosen = min(options)[1]
            why[chosen] = 2
            return {chosen}
        return
    v = s['name']
    purchases = [t for t,val in enumerate(fills[-9:,v]) if val==1]
    if purchases:
        s['paid'] = True
    if key in ('C','J'):
        if not s['paid'] and v in p.first and v not in pick(p) and not actual:
            s.clear()
            why[v] = 6
            for w in p.first:
                if w in pick(p) and (key=='C' or w in p.base):
                    why[w] = 5
                    return {w}
            return set()
        return
    if not s['paid']:
        return
    if not s.get('positive'):
        if key=='B':
            if v not in actual or not d['fresh'][i-1,v]:
                return
            if purchases:
                base = d['hour_o'][i-1,purchases[-1],v]
            elif d['fresh'][i-2,v]:
                base = d['c'][i-2,v]
            else:
                return
            if base<d['c'][i-1,v]:
                why[v] = 3
                s['positive'] = True
            return
        why[v] = 3
        s['positive'] = True
    y = view(d,i-1)
    additional = set()
    for j in p.base-old:
        if {j,v}.issubset(p.first) and {j,v}.issubset(y.first):
            if p.x[j]>p.x[v] and y.x[j]<=y.x[v]:
                why[j] = 4
                additional.add(j)
    if additional:
        return old|additional
