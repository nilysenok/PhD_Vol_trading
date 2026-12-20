import numpy as np
from daily3 import take
from daily3 import frame

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        return p.base
    if s or old.sum()!=3:
        return
    u = take(p)
    if u.sum()!=3 or np.array_equal(old,u) or not p.valid[old].all():
        return
    q = frame(d,i-1)
    a = p.first[(u&~old)[p.first]][0]
    b = p.first[(old&~u)[p.first]][-1]
    if a in q.first[:3] or not (q.valid[a] and q.valid[b] and q.x[a]<=q.x[b] and p.x[a]>p.x[b]):
        return
    trace[a] = 1
    values = d['c'][i-3:i]
    moves = np.round(values[1:]/values[:-1],12)
    fresh = d['fresh'][i-3:i]
    good = fresh.all(0)
    if key not in 'DF' and not moves[1,a]>1:
        return
    if key in 'AG':
        test = np.median(moves[:,old],axis=1).round(12)
        if not (good[a] and good[old].all() and (moves[:,a]>1).all() and (moves[:,a]>test).all()):
            return
    if key in 'BI':
        pool = np.flatnonzero(good&~u)
        if len(pool)<2:
            return
        ratios = moves[:,pool]
        if (ratios.max(1)<=1).any() or len(set(ratios.argmax(1)))<2:
            return
    if key in 'CJ':
        other = u.copy()
        other[a] = False
        if not fresh[1:,other].all() or not (moves[1,other]<1).all():
            return
    if key in 'GIJ' and h[b]:
        trace[a] = 4
        return
    out = old.copy()
    out[b],out[a] = False,True
    if key=='D':
        out = u
    trace[out&~old] = 2
    trace[old&~out] = 3
    s['changed'] = True
    return out
