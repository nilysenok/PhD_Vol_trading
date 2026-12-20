import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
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
        others=np.flatnonzero(p.base&(np.arange(len(old))!=j))
        if key in 'AE':
            waiting=[q for q in others if not h[q] and d['hour_k'][i-1,-1,q]
                     and (key=='E' or not np.any(fills[start[q]:,q]>0))]
            allow=not (on[-1] and waiting)
        elif key=='B':
            allow=not any(start[q]<=t and not held[t-1,q] and not (fills[t:,q]>0).any()
                          and d['hour_k'][:i,:,q].ravel()[t-1:].all() for q in others)
        else:
            allow=key!='D' and any(start[q]<=t and (key=='F' or held[t-1,q])
                                     and (fills[t+1:,q]<0).any() for q in others)
        trace[j]=1 if allow else 2
        team[j]=allow
    return team if p.meeting or (team!=old).any() else None
