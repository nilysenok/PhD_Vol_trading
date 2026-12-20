import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.init or p.meeting:
        s['pick']=[j for j in p.first if j in p.base]
        assert set(s['pick'])==p.base
    order=s['pick']
    active=actual&old&p.base
    if p.init or p.meeting:
        s['signal']=i
    team=set(order[:2]) if key=='D' else active.copy()
    if key!='D' and len(active)<2:
        for q in order:
            if len(team)<2:
                team.add(q)
    elif key not in 'DE' and len(active)==2 and len(p.base)==3:
        j,=p.base-active
        x,y=sorted(active)
        def bought(v):
            return next(t for t in range(9*i-1,-1,-1) if fills[t,v]==1)
        left,right=bought(x),bought(y)
        day=max(left,right)//9
        allowable=day+1<i and all(d['fresh'][u,k] for u in range(day,i) for k in (x,y,j))
        permit=False
        if allowable:
            def closing(t,k):
                return round(d['c'][t,k],12)
            def gain(u,v,k):
                return math.log(closing(v,k)/closing(u,k))
            def mean(u,v):
                return round((gain(u,v,x)+gain(u,v,y))/2,10)
            if key=='A':
                def record(k):
                    mark=closing(i-1,k)
                    return all(closing(u,k)<mark for u in range(day,i-1))
                permit=record(j) and not record(x) and not record(y)
            else:
                origin=day if key=='F' else None
                losses=[]
                for z in range(day+1,i):
                    if mean(z-1,z)<0:
                        if key=='B':
                            origin=z
                        if key=='C' and round(gain(z-1,z,j),10)<0:
                            origin=z
                            losses.append(-gain(z-1,z,j))
                if origin is not None:
                    need=round(math.fsum(losses),10) if key=='C' else max(0,mean(origin,i-1))
                    permit=round(gain(origin,i-1,j),10)>need
        why[j]=1 if permit else 2
        if permit:
            team.add(j)
    if p.meeting or p.init or team!=old:
        return team
