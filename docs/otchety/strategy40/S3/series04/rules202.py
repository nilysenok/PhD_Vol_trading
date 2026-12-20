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
        losses=opening[sold]<opening[purchases]
        if key=='A':
            allow=not (losses[1:]&losses[:-1]).any()
        elif key=='B':
            off=np.flatnonzero(~on[t:])
            begin=t+off[-1]+1 if len(off) else t
            v=marks[begin:]
            v=v[np.isfinite(v)]
            allow=bool(len(v)) and (v.max()<min(paid,received) or v.min()>max(paid,received))
        elif key in 'CF':
            accum=0.
            for left,right in zip(purchases if key=='C' else [b],sold if key=='C' else [t]):
                u=np.flatnonzero(np.isfinite(opening[left:right+1]))+left
                same=u[1:]//9==u[:-1]//9
                accum+=np.log(marks[u[:-1]]/opening[u[:-1]]).sum()
                accum+=np.log(opening[u[1:][same]]/marks[u[:-1][same]]).sum()
            allow=np.round(accum,12)>0
        else:
            allow=key=='E' and not losses[-1]
        trace[j]=1 if allow else 2
        team[j]=allow
    return team if p.meeting or (team!=old).any() else None
