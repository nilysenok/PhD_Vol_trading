import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key=='D':
        return p.base if p.meeting else None
    levels=s.setdefault('level',{})
    close=d['hour_c'][:i].reshape(-1,len(old)).round(12)
    def ceiling(t,j):
        marks=close[:t+1,j]
        xs=marks[np.isfinite(marks)]
        return xs[-9:].max() if len(xs)>=9 else np.inf
    if key in 'ABE':
        for j,t in list(levels.items()):
            if not p.base[j]:
                del levels[j]
                continue
            if key=='E':
                continue
            v=close[t:,j]
            xs=v[np.isfinite(v)]
            if len(xs)>1 and xs[-1]>(ceiling(t,j) if key=='A' else xs[:-1].max()):
                trace[j]=3
                del levels[j]
        if key in 'AE':
            for j in np.flatnonzero(p.base&~h&p.expired[-9:].any(0)):
                u=len(held)-9+np.flatnonzero(p.expired[-9:,j])[-1]
                if not (fills[u:,j]>0).any():
                    levels[j]=np.flatnonzero(p.orders[:u,j]>0)[-1]
                    trace[j]=1
                    after=close[u+1:,j]
                    after=after[np.isfinite(after)]
                    if key=='A' and len(after) and after[-1]>ceiling(levels[j],j):
                        del levels[j]
                        trace[j]=6
        if key in 'BE' and p.meeting and (old&~p.base).any():
            for j in np.flatnonzero(p.pending&p.base):
                levels[j]=np.flatnonzero(p.orders[:,j]>0)[-1]
                trace[j]=2
        team=p.base.copy()
        team[list(levels)]=False
        if p.meeting or (team!=old).any():
            return team
        return None
    live=old&h&d['hour_k'][i-1,8]
    out=old&~p.base
    keep=live&out
    if p.meeting:
        levels.clear()
    else:
        for j,v in list(levels.items()):
            if (close[-9:,j]<v).any():
                levels[j]=np.inf
    if not p.meeting and not (out&~keep).any():
        return old if out.any() else None
    team=keep|(live&p.base)
    pool=p.base&~team
    for j,v in levels.items():
        if not np.isfinite(v):
            pool[j]=False
    ix=np.flatnonzero(pool)
    ix=ix[np.argsort(-np.where(p.valid,p.x,-np.inf)[ix],kind='stable')]
    team[ix[:3-team.sum()]]=True
    for j in list(levels):
        if team[j]:
            trace[j]=3
            del levels[j]
        elif not np.isfinite(levels[j]):
            trace[j]=5
    if p.meeting and keep.any():
        for j in np.flatnonzero(p.base&~team&d['hour_k'][i-1,8]):
            trace[j]=4
            if key=='C':
                levels[j]=ceiling(len(held)-1,j)
    return team
