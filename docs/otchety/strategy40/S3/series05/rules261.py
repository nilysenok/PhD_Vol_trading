import numpy as np
from daily3 import take
from daily3 import frame

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    dates = s.setdefault('dates',np.full(len(old),len(d['row'])+1))
    dates[old] = np.minimum(dates[old],i-1)
    if p.meeting:
        s['used'] = False
        return p.base
    if s.get('used') or key=='E':
        return
    u = take(p)
    pool = p.first[(u&~old&p.active&~h)[p.first]]
    kept = p.first[(old&~u&p.active&h)[p.first]]
    if not len(pool) or not len(kept):
        return
    a,b = pool[0],kept[-1]
    q = frame(d,i-1)
    if not (p.x[a]>p.x[b] and q.valid[[a,b]].all() and q.x[a]<=q.x[b]):
        return
    code = 2
    if key!='D':
        z = np.flatnonzero(fills[:,b]>0)[-1]
        field = 'hour_c' if key in 'CGJ' else 'hour_o'
        stamps = d[field][:i].reshape(-1,len(old))[:,[a,b]]
        if key in 'CJ':
            k = d['hour_k'][:i].reshape(-1,len(old))[:,[a,b]].all(1)
            if key=='J':
                breaks = np.flatnonzero(~k[z:])
                if len(breaks):
                    z += breaks[-1]+1
            hits = np.flatnonzero(k[z:]&np.isfinite(stamps[z:]).all(1))
            z = z+hits[0] if len(hits) else len(k)
        if z>=len(stamps) or not np.isfinite(stamps[z]).all():
            trace[a] = 6
            return
        x,y = np.round(d['c'][i-1,[a,b]]/stamps[z],12)
        if key in 'BI' and x==y:
            if key=='I' or (min(i,dates[a]),a)>(dates[b],b):
                trace[a] = 4
                return
            code = 5
        elif (key!='F' and x<=y) or (key in 'AFG' and x<=1):
            trace[a] = 1
            return
    v = old.copy()
    v[a],v[b] = True,False
    trace[a],trace[b] = code,3
    s['used'] = True
    return v
