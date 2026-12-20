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
    names = p.first[:3]
    if not len(names):
        s.clear()
        return
    hit = np.intersect1d(names,q.first[3:])
    stamp = s.setdefault('date',np.zeros(len(old),int))
    stamp[~np.isin(np.arange(len(old)),names)] = 0
    j = names[0]
    if key in 'BI':
        hit = hit[hit!=j]
    stamp[hit] = i
    trace[hit] = 1
    if key=='D':
        if p.passed[hit].any():
            return take(p)
        return
    if key in 'CFJ':
        if len(names)<2 or not p.passed[names[:2]].all():
            return
        who = names[:2]
        if key!='F' and (not stamp[who].all() or key=='C' and stamp[j]==stamp[who[1]]):
            return
    else:
        if not p.passed[j]:
            return
        if key in 'AG':
            path = d['hour_k'][i-2:i,:,j].ravel()[-10:]
            if not path[-1] or path.all() or key=='A' and j not in q.first[3:4]:
                return
        if key in 'BI' and not stamp[j]:
            return
        who = names[:1]
    trace[who] = 2
    stamp[who] = 0
    if key=='I':
        return take(p)
    team = np.isin(np.arange(len(old)),who)
    seq = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
    keep = seq[(old&~team)[seq]][:3-len(who)]
    team[keep] = True
    return team
