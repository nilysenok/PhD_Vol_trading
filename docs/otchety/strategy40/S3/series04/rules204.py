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
            group={}
            for q in np.flatnonzero(p.base&p.prev&~h):
                deals=np.flatnonzero(fills[start[q]:,q]!=0)+start[q]
                if len(deals)>=2 and deals[-1]//9==t//9:
                    group[q]=deals[-1]
            winner=min(group)
            if len(group)>1 and key=='C':
                records=np.zeros((i,len(old)),bool)
                for q,z in group.items():
                    xs=d['hour_c'][:i,:,q].ravel()[z:].round(12)
                    xs=np.where(np.isfinite(xs),xs,-np.inf)
                    hits=np.flatnonzero(xs[1:]>np.maximum.accumulate(xs)[:-1])+z+1
                    records[hits//9,q]=True
                days=np.flatnonzero(records.sum(1)==1)
                days=days[days>t//9]
                winner=np.argmax(records[days[0]]) if len(days) else None
            allow=winner==j
        else:
            v=d['hour_k'][:i].reshape(-1,len(old))
            up=v[1:]&~v[:-1]
            starts=np.flatnonzero(up[t-1:,j])+t
            allow=bool(len(starts)) and bool(on[-1])
            if allow and key!='D':
                u=starts[-1]
                others=(held[t-1] & (np.arange(len(old))!=j))
                if key=='A':
                    low=9*(u//9)-1
                    allow=not up[low:low+9,others].any()
                else:
                    rising=up[u:,others]
                    falling=(~v[u+1:,others])&v[u:-1,others]
                    allow=(rising&(np.maximum.accumulate(falling,axis=0) if key=='B' else True)).any()
        trace[j]=(1 if allow else 2)+(2 if key in 'CF' and len(group)>1 else 0)
        team[j]=allow
    return team if p.meeting or (team!=old).any() else None
