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
    if s:
        return
    eligible = take(p)
    free = old&~eligible&~h
    if old.sum()==3 and not free.any():
        return
    pool = p.first[:3]
    pool = pool[~old[pool]&eligible[pool]&d['hour_k'][i-1,8,pool]]
    if len(pool)<2:
        return
    choices = {}
    for j in pool:
        k = d['hour_k'][:i,:,j].ravel()
        off = np.flatnonzero(~k)
        if not len(off):
            continue
        begin = off[-1]+1
        if not np.isfinite(d['hour_c'][:i,:,j].ravel()[begin]):
            continue
        for t in range(i-2,-1,-1):
            x = d['hh'][t].round(12)
            valid = d['fresh'][t]&np.isfinite(x)&(x>0)
            if not valid[j]:
                break
            above = (x>x[j])|((x==x[j])&(np.arange(len(old))<j))
            if (above&valid).sum()>=3:
                choices[j] = t+1,begin//9
                break
    if len(choices)<2:
        return
    s['used'] = True
    trace[list(choices)] = 1
    scores = {}
    for j,(l,k) in choices.items():
        if key in 'AG' and k<=l or key in 'BI' and k>=l:
            continue
        if key=='B':
            c = d['c'][:i,j][d['fresh'][:i,j]][-127:]
            if len(c)<127 or c[-1]<=max(c[:-1]):
                continue
        scores[j] = dict(A=l,B=-l,C=abs(l-k),D=0,E=l,F=k,
                         G=-k,I=-l,J=-abs(l-k))[key]
    if not scores:
        return
    win = min(scores,key=scores.get)
    team = old.copy()
    if old.sum()==3:
        seq = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        loser = seq[free[seq]][-1]
        trace[loser],team[loser] = 3,False
    trace[win],team[win] = 2,True
    return team
