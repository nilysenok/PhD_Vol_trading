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
        r = p.base.copy()
        if key=='D' or len(p.first)<3:
            return r
        top,res = p.first[:3],p.first[3:]
        fail = top[~p.passed[top]]
        if not len(fail):
            return r
        good = res[p.passed[res]]
        if key in 'EF':
            add = good[:len(fail) if key=='E' else 1]
            r[add],trace[add] = True,2
        else:
            if key in 'AG':
                if not len(good) or p.passed[top[2]]:
                    return r
                z = good[0]
            else:
                z = fail[0]
            s.update(z=z,res=np.isin(np.arange(len(r)),res))
            trace[z] = 1
        return r
    if not s:
        return
    z = s['z']
    if key in 'CJ':
        q = frame(d,i-1)
        if not q.full[z] or not p.full[z]:
            return
        ok = q.full&p.full&p.passed&s['res']&(q.x<q.x[z])&(p.x>p.x[z])
        if key=='C':
            ok &= (q.y<q.y[z])&(p.y>p.y[z])
        if not ok.any():
            return
        z = p.first[ok[p.first]][0]
    else:
        if not (p.valid[z] and p.passed[z]):
            return
        if key=='A':
            times = np.flatnonzero(d['fresh'][:i-1,z])[-125:]
            if len(times)<125 or d['c'][i-1,z]<=d['c'][times,z].max():
                return
        if key=='G' and p.x[z]!=1:
            return
        if key=='I' and z not in p.first[:3]:
            trace[z] = 3
            s.clear()
            return
    trace[z] = 2
    out = old.copy()
    out[z] = True
    s.clear()
    return out
