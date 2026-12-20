import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        return p.base
    from daily3 import frame
    q = frame(d,i-1)
    for j in p.first[:3]:
        if not p.passed[j] or old[j] or j not in q.first[3:]:
            continue
        path = d['hour_k'][i-2:i,:,j].ravel()[-10:]
        if not path[-1] or path.all():
            continue
        b = np.flatnonzero(~path)[-1]
        o = d['hour_o'][i-1,:,j]
        c = d['hour_c'][i-1,:,j]
        valid = np.flatnonzero(np.isfinite(o)&np.isfinite(c))
        if b not in valid:
            continue
        u,v = valid[0],valid[-1]
        start = o[u]
        if key in 'AG':
            top = valid[c[valid]==c[valid].max()]
            if b>=top[-1 if key=='A' else 0]:
                continue
        elif key in 'BEI':
            y = d['c'][:i-1,j][d['fresh'][:i-1,j]][-125:]
            if len(y)<125 or min(start,c[u])<=y[-1]:
                continue
            if key!='E' and b!=u:
                continue
            if key=='B':
                x = (c[valid]/np.maximum(c[valid],y.max())).round(12)
                if x[0]>=p.x[j] or not (x[1:]>=p.x[j]).any():
                    continue
        elif key in 'CFJ':
            choices = valid if key=='J' else valid[:-1]
            if key!='F':
                choices = choices[choices>b]
            if c[b]<=start or not (c[choices]<=start).any():
                continue
        seq = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        team = np.zeros_like(old)
        team[seq[old[seq]][:2]] = True
        trace[j] = b+1
        team[j] = True
        return team
