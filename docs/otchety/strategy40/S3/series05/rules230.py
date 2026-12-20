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
    previous = frame(d,i-1)
    today = np.isin(np.arange(17),p.first[:3])
    prior = np.isin(np.arange(17),previous.first[:3])
    eligible = today&p.passed
    possible = eligible&~old
    k = d['hour_k'][i-1]
    active = k[8]
    if key in 'AG':
        possible &= active&~prior
    elif key in 'BI':
        possible &= prior^previous.passed
    elif key in 'CJ':
        rise = (k&~np.vstack((d['hour_k'][i-2,8],k[:-1]))).any(0)
        possible &= prior&active&rise
    elif key in 'DF':
        possible &= active
    names = p.first[possible[p.first]]
    if not len(names):
        return
    j = names[0]
    if key in 'CF' and h.sum()>=3:
        trace[j] = 4
        return
    team = old.copy()
    if team.sum()==3:
        replace = old&~eligible
        if key not in 'GIJ':
            replace &= ~h
        if key in 'BEI':
            replace &= p.base
        seq = np.flatnonzero(replace)
        if not len(seq):
            trace[j] = 4
            return
        x = np.where(p.valid,p.x,-np.inf)
        out = seq[np.argsort(-x[seq],kind='stable')[-1]]
        team[out] = False
        trace[out] = 3 if h[out] else 2
    team[j] = True
    trace[j] = 1
    return team
