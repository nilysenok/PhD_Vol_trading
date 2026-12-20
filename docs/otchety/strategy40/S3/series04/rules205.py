import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    hist=s.setdefault('hist',np.zeros_like(d['fresh']))
    hist[i-1],hist[i]=p.prev,p.base
    meet=s.setdefault('meet',np.zeros(len(d['row']),bool))
    meet[i]=p.meeting
    start=s.setdefault('birth',np.full(len(old),len(held)-9))
    start[~p.prev]=9*i
    team=p.base.copy()
    for j in np.flatnonzero(p.base&p.prev&~h):
        first=start[j]
        executed=fills[first:,j]
        purchases=np.flatnonzero(executed>0)+first
        if not len(purchases):
            continue
        sold=np.flatnonzero(executed<0)+first
        sold=sold[sold>purchases[0]]
        assert len(purchases)==len(sold)
        b,t=purchases[-1],sold[-1]
        opening=d['hour_o'][:i,:,j].ravel().round(12)
        marks=d['hour_c'][:i,:,j].ravel().round(12)
        on=d['hour_k'][:i,:,j].ravel()
        paid,received=opening[b],opening[t]
        day=t//9
        neighbors=hist[day].copy()
        neighbors[j]=False
        if key=='A':
            allow=(hist[day+1:i+1]!=hist[day]).any()
        elif key=='B':
            turns=np.flatnonzero(on[t:]&~on[t-1:-1])+t
            allow=bool(on[-1] and len(turns) and neighbors.sum()==2
                       and hist[day:turns[-1]//9+1,neighbors].all())
        elif key=='C':
            prices=marks[t:]
            prices=np.where(np.isfinite(prices),prices,-np.inf)
            previous=np.maximum.accumulate(prices)[:-1]
            higher=np.flatnonzero(np.isfinite(previous)&(prices[1:]>previous))+t+1
            allow=not hist[higher//9][:,neighbors].all()
        elif key=='E':
            allow=meet[day+1:i+1].any()
        else:
            allow=key=='F' and not hist[day+1:i+1,neighbors].all()
        trace[j]=1 if allow else 2
        team[j]=allow
    return team if p.meeting or (team!=old).any() else None
