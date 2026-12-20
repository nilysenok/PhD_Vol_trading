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
    from daily3 import frame
    q = frame(d,i-1)
    pool = take(p)
    wait = s.setdefault('wait',np.full(len(old),np.nan))
    wait[old|~pool] = np.nan
    for j in np.flatnonzero(pool&~old):
        if np.isfinite(wait[j]):
            trace[j] = 2 if key=='I' or d['c'][i-1,j]>=wait[j] else 3
            continue
        a = d['c'][:i,j][d['fresh'][:i,j]][-127:]
        if len(a)<127 or not q.valid[j]:
            continue
        m,n = a[:-1].max(),a[1:].max()
        rise = p.x[j]>q.x[j]
        drop = m>n and rise
        if key in 'BI' and drop:
            wait[j] = a[-2]
            trace[j] = 4
        if key in 'AG':
            ok = rise and a[-1]>a[-2] and (key=='G' or n==m)
        elif key in 'DEF':
            ok = {'D':rise,'E':drop,'F':a[-1]>m}[key]
        elif key in 'CJ' and a[-1]>m:
            ok = True
            for t in range(i-(5 if key=='C' else 1),i):
                u = frame(d,t)
                ok &= u.valid[j] and j not in u.first[:3]
        else:
            ok = False
        if ok:
            trace[j] = 1
    if np.isin(trace,[1,2]).any():
        s.clear()
        return pool
