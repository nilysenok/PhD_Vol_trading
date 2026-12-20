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
    if 'done' in s:
        return
    u = take(p)
    wait = s.setdefault('wait',np.zeros_like(old))
    wait &= u
    for j in p.first[:3]:
        if old[j] or not u[j]:
            continue
        if key=='D':
            ok = True
        else:
            dates = np.flatnonzero(d['fresh'][:i,j])[-65:]
            if len(dates)<65 or dates[-2]!=i-2:
                continue
            prices = d['c'][dates,j]
            rf = d['rf'][dates]
            q = prices[-2:]/prices[:2]-1
            r = np.expm1(rf[-2:]-rf[:2])
            dq,dr = np.round([q[1]-q[0],r[1]-r[0]],12)
            cross = not d['passed'][i-2,j]
            if key in 'AG':
                path = d['hour_k'][i-2:i,:,j].ravel()[-10:]
                ok = cross and path[-1] and (key=='G' or not path.all())
            elif key in 'BI':
                ok = wait[j] and dq>0 and (key=='I' or dr>0)
                if cross and dq*dr<0:
                    wait[j] = True
                    trace[j] = 1
            elif key=='E':
                ok = cross
            else:
                ok = dq>0 and (key=='F' or cross) and (key=='J' or q[1]>r[0])
        if not ok:
            continue
        team = old.copy()
        if team.sum()==3:
            order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
            out = order[(old&~u)[order]][-1]
            team[out],trace[out] = False,3
        team[j],trace[j] = True,2
        s['done'] = True
        return team
