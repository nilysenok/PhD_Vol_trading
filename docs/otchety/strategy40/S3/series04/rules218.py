import numpy as np
from daily3 import take
from daily3 import frame
from rules190 import decide as decide190
LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key=='D':
        return decide190(d,p,key,s,old,held,fills,trace)
    q=s.setdefault('age',{})
    active=d['hour_k'][i-1,8]
    for j,(day,level) in list(q.items()):
        if key!='F' and (not d['hour_k'][i-1,:,j].all() or
                (key=='B' and (d['hour_c'][i-1,:,j].round(12)<level).any())):
            trace[j]=2
            del q[j]
    release=old&~p.prev&~h
    if not p.meeting and not release.any():
        return None
    team=old&h
    sold=release&(fills[-9:]<0).any(0)
    trace[sold]=5
    if sold.any() and key!='E':
        picks=[]
        for j,(day,level) in q.items():
            if not (p.valid[j] and p.passed[j] and active[j]) or team[j]:
                continue
            if key=='C':
                prior=d['hour_c'][day:i-1,:,j].ravel()
                prev=np.r_[level,prior[np.isfinite(prior)].round(12)]
                if d['c'][i-1,j].round(12)<=prev.max():
                    continue
            picks.append((-day if key=='C' else day,j))
        if picks:
            winner=min(picks)[1]
            team[winner]=True
            trace[winner]=7 if p.base[winner] else 8
    slots=np.flatnonzero(p.base&~team)
    sort=np.argsort(-np.where(p.valid,p.x,-np.inf)[slots],kind='stable')
    team[slots[sort[:3-team.sum()]]]=True
    for j in list(q):
        if team[j]:
            del q[j]
    if not (h&team&~p.base).any():
        q.clear()
    elif p.meeting and key!='E':
        for j in np.flatnonzero(p.base&~team&active&d['fresh'][i-1]):
            if j not in q:
                trace[j]=1
                q[j]=(i,d['c'][i-1,j].round(12))
    return team
