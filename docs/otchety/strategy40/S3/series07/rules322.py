import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    t=i-1
    since=s.setdefault('since',np.zeros(17,int))
    since[p.base&~p.prev]=i
    wait=s.setdefault('wait',np.zeros(17))
    wait[~p.base]=0
    known,end,start,w,_,_=d['fomc'][i]
    early=key in 'ADG'
    event=(end or (early and start)) if key not in 'GIJ' else (
         not (start or end) and (w in (2,3) or (early and w==1)))
    team=p.base.copy()
    cash=d['hour_o'].reshape(-1,17)
    for j in np.flatnonzero(p.base):
        last=d['hour_c'][t,8,j].round(12)
        valid=np.isfinite(last) and last>0
        if wait[j]>0:
            if valid and last>=wait[j]:
                wait[j]=0
            else:
                team[j]=False
            continue
        if not (known and event):
            continue
        a=since[j]*9
        buys=np.flatnonzero(fills[a:,j]>0)+a
        owned=held[-1,j]
        if early:
            if key=='D':
                team[j]=owned or buys.size>0
            elif not owned and buys.size:
                sell=np.flatnonzero(fills[a:,j]<0)[-1]+a
                assert sell>buys[-1]
                team[j]=cash[sell,j].round(12)>=cash[buys[-1],j].round(12)
        elif key in 'BEI':
            if owned or since[j]>t or (key=='E')!=bool(not buys.size):
                continue
            path=d['hour_k'].reshape(-1,17)[t*9-1:i*9,j]
            if (path[:-1]&~path[1:]).any():
                mark=cash[buys[-1] if buys.size else 9*t,j].round(12)
                if np.isfinite(mark) and mark>0 and not (valid and last>=mark):
                    wait[j]=mark
                    team[j]=False
        elif owned and valid and (buys.size==1 if key=='F' else buys.size>1):
            values=d['hour_c'][buys[-1]//9:t,8,j].round(12)
            best=max(cash[buys[-1],j].round(12),np.max(values[np.isfinite(values)],initial=0))
            team[j]=last>best
    trace[p.base&~team]=1
    return team
