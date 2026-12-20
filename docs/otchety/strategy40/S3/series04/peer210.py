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
    if key in 'DE':
        team=set(order[:1 if key=='D' else 2])
    elif not active:
        team=set(order[:1])
    elif len(active)==2:
        team=active
    else:
        first,=active
        team={first}
        start=next(z//9 for z in range(i*9-1,-1,-1) if fills[z,first]==1)
        for paper in order:
            if paper==first:
                continue
            why[paper]=1
            if start+1==i or any(not d['fresh'][t,y] for t in range(start,i) for y in (first,paper)):
                continue
            def close(day,y):
                return round(d['c'][day,y],12)
            top=close(start,first)
            base=close(start,paper)
            fell=False
            steps=[]
            for day in range(start+1,i):
                a=close(day,first)
                b=close(day,paper)
                fell|=b<base
                if key=='F' or (key=='A' and a<close(day-1,first)) or (key=='B' and a<=top):
                    steps.append(math.log(b/close(day-1,paper)))
                top=max(top,a)
            permit=(fell and b>=base) if key=='C' else round(math.fsum(steps),10)>0
            why[paper]=3 if permit else 2
            if permit:
                team.add(paper)
                break
    if p.meeting or p.init or team!=old:
        return team
