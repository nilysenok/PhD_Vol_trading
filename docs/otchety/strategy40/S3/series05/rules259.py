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
    if 'done' in s or old.sum()!=3:
        return
    u = take(p)
    if not s:
        q = frame(d,i-1)
        new = u&~old&~h
        new[q.first[:3]] = False
        buy = p.first[new[p.first]]
        sell = p.first[(old&~u&p.active)[p.first]]
        if not len(buy) or not len(sell) or p.x[buy[0]]<=p.x[sell[-1]]:
            return
        a,b = buy[0],sell[-1]
        s.update(a=a,b=b,t=i)
        if key=='F':
            s['done'] = True
        trace[a],trace[b] = 1,2
        v = old.copy()
        v[a],v[b] = True,False
        return v
    a,b,t = s['a'],s['b'],s['t']
    events = fills[9*t:,a]
    bought = np.flatnonzero(events>0)
    if len(bought) and bought[0]>=len(events)-9:
        trace[a] = 6
    out = p.valid[a] and not u[a]
    ok = p.valid[b] and p.active[b] and p.passed[b]
    if key in 'AG':
        if len(bought):
            s['done'] = True
            return
        if not out:
            return
        ok &= key=='G' or d['hour_k'][t:i,:,b].all()
    elif key in 'BIE':
        if key!='E' and 'exited' not in s:
            if not out:
                return
            s['exited'] = True
            trace[a] = 5
        if not (u[b] and p.active[b]):
            return
        ok = key!='B' or d['c'][i-1,b]>d['c'][t-1,b]
    elif key in 'CJ':
        if not len(bought) or key=='C' and not (events[bought[0]+1:]<0).any():
            return
    else:
        if not out:
            return
        ok = True
    s['done'] = True
    trace[b] = 3 if ok else 4
    if ok:
        v = old.copy()
        v[b],v[a] = True,False
        return v
