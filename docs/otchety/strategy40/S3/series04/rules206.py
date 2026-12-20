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
        if key in 'CF':
            morning=not np.isfinite(opening[t//9*9:t]).any()
            allow=morning==(key=='F')
        else:
            net=night=loss=0.
            many=key in 'BE'
            for left,right in zip(purchases if many else [b],sold if many else [t]):
                net+=np.log(opening[right]/opening[left])
                v=np.flatnonzero(np.isfinite(opening[left:right+1]))+left
                different=v[1:]//9!=v[:-1]//9
                steps=np.log(opening[v[1:][different]]/marks[v[:-1][different]])
                night+=steps.sum()
                loss+=np.minimum(steps,0).sum()
            if many:
                allow=np.round(loss,10)>=0 or np.round(net-night+loss if key=='B' else net,10)>0
            else:
                allow=not (np.round(night,10)>0 and np.round(net-night,10)<=0) if key=='A' else np.round(net,10)>0
                if not allow:
                    for day in range(t//9+1,i):
                        valid=np.flatnonzero(np.isfinite(opening[9*day:9*day+9]))+9*day
                        if len(valid) and np.round(np.log(marks[valid[-1]]/opening[valid[0]]),10)>0:
                            allow=True
                            break
        trace[j]=1 if allow else 2
        team[j]=allow
    return team if p.meeting or (team!=old).any() else None
