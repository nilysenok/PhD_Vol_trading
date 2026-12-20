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
        mask = p.base&~old&~h
        trace[mask] = 1
        s.update(start=i,track=mask,levels={},rising=mask.copy())
        return p.base
    if 'start' not in s or key=='E':
        return
    live,t = s['track'],s['start']
    done = live&(fills[-9:]>0).any(0)
    trace[done] = 2
    live[done] = False
    if not live.any():
        return
    q = frame(d,i-1)
    s['rising'] &= p.valid&q.valid&(p.x>q.x)
    r = old.copy()
    for j in np.flatnonzero(live):
        if key=='B' and not d['fresh'][t,j]:
            trace[j],live[j] = 5,False
            continue
        if not p.valid[j]:
            continue
        if j in s['levels']:
            if p.x[j]<=s['levels'][j]:
                continue
        else:
            if j in p.first[:3]:
                continue
            if key in 'BI':
                stamp = t if key=='B' else t-1
                if d['c'][i-1,j]>=d['c'][stamp,j]:
                    continue
            if key=='F':
                s['levels'][j] = -np.inf
                trace[j] = 4
                continue
            over = q.valid&q.valid[j]&(q.x<q.x[j])&(p.x>p.x[j])
            rivals = p.first[over[p.first]]
            if len(rivals)>=2:
                if key=='A' and s['rising'][j] or key=='G' and p.x[j]>q.x[j]:
                    trace[j] = 4
                    continue
                if key in 'CJ':
                    s['levels'][j] = p.x[rivals[int(key=='C')]]
                    trace[j] = 4
                    continue
        r[j] = live[j] = False
        trace[j] = 3
    if not np.array_equal(old,r):
        return r
