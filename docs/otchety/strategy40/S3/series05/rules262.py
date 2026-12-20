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
        fresh = p.first[(p.base&~old&~h)[p.first]]
        if len(fresh) and key!='E':
            s.update(first=fresh[0],start=i)
            trace[fresh[0]] = 1
        return p.base
    if not s:
        return
    a,t = s['first'],s['start']
    if (fills[-9:,a]>0).any():
        s.clear()
        trace[a] = 2
        return
    ok = True
    threshold = None
    if key in 'AFG':
        if not p.valid[a] or take(p)[a]:
            return
        seen = np.isfinite(d['hour_c'][t:i,:,a])
        if key=='A':
            ok = not (seen&d['hour_k'][t:i,:,a]).any()
        if key=='G':
            ok = not seen.any()
    if key in 'BI':
        path = d['hour_k'][t-1:i,:,a].ravel()[8:]
        starts = np.flatnonzero(~path[:-1]&path[1:])
        if not len(starts):
            return
        y = starts[0]
        day = t+y//9
        if day==i-1:
            trace[a] = 6
        if path[y+1:].all():
            return
        if key=='B':
            prior = frame(d,day)
            ok = prior.valid[a]
            threshold = prior.x[a]
    if key in 'CJ' and not (fills[-9:]>0).any():
        return
    s.clear()
    pool = p.first[(~old&~h&p.passed&p.active)[p.first]]
    if key!='C' and (not len(pool) or not ok or threshold is not None and p.x[pool[0]]<=threshold):
        trace[a] = 3
        return
    team = old.copy()
    team[a],trace[a] = False,4
    if key!='C':
        team[pool[0]],trace[pool[0]] = True,5
    return team
