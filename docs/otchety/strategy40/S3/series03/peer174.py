import numpy as np
from roles3 import check,pick


def vote(d,p,last,key,a,j,others):
    t = p.day-1
    def higher(i,k,strict=True):
        if not d['fresh'][i,a] or not d['fresh'][i,k]:
            return False
        v,b = [np.round(d['hh'][i,z],12) for z in (k,a)]
        if not np.isfinite(v+b) or min(v,b)<=0:
            return False
        return v>b if strict else v<=b
    if key in 'AD':
        crossed = {z for z in others|{j} if higher(t-1,z,False) and higher(t,z)}
        return j in crossed and (key=='D' or len(crossed)>1)
    if key in 'BE':
        first = next((z for i in range(last,t) for z in sorted(others) if higher(i,z)),None)
        return higher(t,j) and first is not None and (key=='E' or first in p.passed and higher(t,first))
    for day in range(last,t+1):
        for z in sorted(others):
            if not (d['fresh'][day-1,z] and d['fresh'][day,z] and
                    d['k'][day,z] and not d['k'][day-1,z]):
                continue
            if all(d['fresh'][last-1,h] for h in (a,j,z)):
                def value(h):
                    return np.round(d['c'][t,h]/d['c'][last-1,h],12)
                if key=='F':
                    return value(j)>value(a)
                return value(j)>value(z)>value(a)
    return False


def collect(d):
    flags = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def event(p,active,s,initial,now):
        if not now:
            return {}
        ordinary = pick(p)
        out = {}
        for k in flags:
            result = ordinary.copy()
            voters = set(p.first)-ordinary-active[k]
            for a,j in zip(sorted(active[k]-ordinary),sorted(ordinary-active[k])):
                if a in p.active&p.passed and a in p.first:
                    if vote(d,p,s['start'],k,a,j,voters):
                        flags[k][p.day,j] = 1
                    else:
                        flags[k][p.day,j] = 2
                        result.discard(j)
                        result.add(a)
            out[k] = result
        s['start'] = p.day
        return out
    r,m = check(d,'ABCDEF',event)
    return r,m,flags


def schedule(d):
    return collect(d)[:2]
