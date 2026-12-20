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
        u=np.flatnonzero(np.isfinite(marks[t:]))+t
        v=marks[u]
        if key=='A':
            rise=on[u]&~on[u-1]
            valid=np.maximum.accumulate(np.where(rise,u,-1))
            fall=np.maximum.accumulate(np.where(~on[u],u,-1))
            allow=((valid>fall)&(u>valid)&(v>=paid)).any()
        elif key=='B':
            allow=((v[:-1]<received)&(v[1:]>=received)).any()
        elif key in 'CF':
            roof=max(paid,received)
            inside=(v<=roof)&(v>=min(paid,received))
            allow=((v>roof)&((key=='F')|np.maximum.accumulate(inside))).any()
        elif key=='D':
            allow=(v>np.nanmax(marks[b:t])).any()
        else:
            allow=False
        trace[j]=1 if allow else 2
        team[j]=allow
    return team if p.meeting or (team!=old).any() else None
