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
            if key=='F':
                why[paper]=3
                team.add(paper)
                break
            why[paper]=1
            if start+1==i or any(not d['fresh'][t,y] for t in range(start,i) for y in (first,paper)):
                continue
            def close(day,y):
                return round(d['c'][day,y],12)
            def ratio(day):
                return round(close(day,paper)/close(day,first),12)
            base=ratio(start)
            prior=base
            latest=None
            score=0
            for day in range(start+1,i):
                v=ratio(day)
                if v<base and v<prior:
                    latest=day
                prior=v
                if close(day,first)>close(day-1,first):
                    score-=1
                elif close(day,paper)>close(day-1,paper):
                    score+=1
            permit=False
            if latest is not None:
                if key=='A':
                    permit=prior>=base
                if key=='B':
                    permit=prior>ratio(i-2) and all(close(z,paper)<close(i-1,paper) for z in range(latest,i-1))
                if key=='C':
                    permit=prior<base and score>0
            why[paper]=3 if permit else 2
            if permit:
                team.add(paper)
                break
    if p.meeting or p.init or team!=old:
        return team
