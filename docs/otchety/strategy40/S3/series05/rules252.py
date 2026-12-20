import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        return p.base
    if s or old.sum()!=3 or not p.valid[old].all():
        return
    outside = p.first[(~old&p.passed&p.active)[p.first]]
    inside = p.first[old[p.first]][::-1]
    if not len(outside):
        return
    first,bottom = outside[0],inside[0]
    whole = np.isfinite(d['hour_c'][i-2:i]+d['hour_o'][i-2:i]).all(1)
    good = whole.all(0)
    if not good[first]:
        trace[first] = 1
    if not good[bottom]:
        trace[bottom] = 2
    if key in 'CJ':
        outside = outside[good[outside]]
        inside = inside[good[inside]] if key=='C' else inside[:1][good[inside[:1]]]
        if not len(outside) or not len(inside):
            return
    a,b = outside[0],inside[0]
    prev = d['hh'][i-2].round(12)
    if not (p.x[a]>p.x[b] and d['fresh'][i-2,[a,b]].all() and
            np.isfinite(prev[[a,b]]).all() and prev[a]>prev[b]>0):
        return
    if key=='A' and not good[a] or key=='G' and not whole[-1,a]:
        return
    if key=='E' and not whole[-1].all() or key=='F' and not (good[a] and good[b]):
        return
    if key=='I' or key=='B' and not whole[-1,b]:
        prior = d['hh'][:i-1,b].round(12)
        complete = np.isfinite(d['hour_o'][:i-1,:,b]+d['hour_c'][:i-1,:,b]).all(1)
        idx = np.flatnonzero(complete&d['fresh'][:i-1,b]&np.isfinite(prior)&(prior>0))
        if not len(idx) or p.x[a]<=prior[idx[-1]]:
            return
    team = old.copy()
    team[b],team[a] = False,True
    trace[a] = 3 if a==first else 4
    s['done'] = True
    return team
