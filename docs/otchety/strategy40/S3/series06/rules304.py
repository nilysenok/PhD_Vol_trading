import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.hist = s.setdefault('days',{})
    p.hist[p.day] = p.base.copy()
    p.fills,p.held = fills,held
    return apply(d,p,key,s.setdefault('breaks',{}),old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    group=np.flatnonzero(held[-1])
    if key=='C':
        if len(group)==1 and d['fresh'][i,j] and d['c'][i,j].round(12)<d['hour_o'][buy//9,buy%9,j].round(12):
            return np.delete(np.arange(17),j)
    elif len(group)==3 and d['fresh'][i-1:i+1,group].all():
        r=(d['c'][i,group].round(12)/d['c'][i-1,group].round(12)).round(12)
        if j==group[r.argmin()] and r.min()<1:
            if key=='A':
                return group[group!=j],9*p.day
            if (r<1).sum()==2:
                return group[r>=1][0]


def recover(d,p,key,j,sale,level):
    if key=='C':
        times,names=np.where(p.fills[sale+1:,level]>0)
        return any(p.hist[(sale+1+u)//9][level[q]] for u,q in zip(times,names))
    if key=='B':
        events=p.fills[sale+1:,level]
        sold=np.flatnonzero(events<0)
        return len(sold)>0 and (events[sold[0]+1:]>0).any()
    others,start=level
    for q in others:
        for u in np.flatnonzero(p.fills[sale+1:,q]<0)+sale+1:
            low=max(start,np.flatnonzero(p.fills[:u,q]>0)[-1])
            idx=np.flatnonzero(p.orders[low:u,q]<0)
            if len(idx):
                t=idx[-1]+low
                if p.hist[u//9][q] and p.hist[t//9][q] and not d['hour_k'][t//9,t%9,q]:
                    return True
    return False
