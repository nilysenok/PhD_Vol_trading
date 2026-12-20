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
        permit=False
        if key=='B':
            for z in range(day+1,i):
                if not all(d['fresh'][r,q] for q in (x,y) for r in (z-1,z)):
                    continue
                def step(q):
                    return round(d['c'][z,q],12)-round(d['c'][z-1,q],12)
                if min(step(x),step(y))<0<max(step(x),step(y)):
                    permit=True
                    break
        else:
            t=9*i
            while t and d['hour_k'][(t-1)//9,(t-1)%9,j]:
                t-=1
            if 0<t<9*i:
                if key=='A':
                    permit=t>=left and t>=right
                if key=='C':
                    permit=t//9 not in (left//9,right//9)
                if key=='F':
                    permit=t//9>=s['signal']
        why[j]=1 if permit else 2
        if permit:
            team.add(j)
    if p.meeting or p.init or team!=old:
        return team
