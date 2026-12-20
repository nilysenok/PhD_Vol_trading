import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    team_all=p.base.copy()
    born=s.setdefault('began',{j:i-1 for j in p.prev})
    for j in p.base-p.prev:
        born[j]=i
    log=s.setdefault('log',{})
    for j in list(log):
        if j not in p.prev:
            del log[j]
    for hour,j in zip(*np.nonzero(fills[-9:])):
        t=9*(i-1)+hour
        if j not in p.prev:
            continue
        record=log.setdefault(j,[])
        if fills[t,j]==1:
            record.append([t])
        elif record:
            assert len(record[-1])==1
            record[-1].append(t)
    team=p.base.copy()
    for j in (p.base&p.prev)-actual:
        deals=log.get(j,[])
        if not deals:
            continue
        entry,exit_=deals[-1]
        def price(t,k='c'):
            return np.round(d['hour_'+k][t//9,t%9,j],12)
        def active(t):
            return d['hour_k'][t//9,t%9,j]
        cost,sale=price(entry,'o'),price(exit_,'o')
        permit=key in 'ABE'
        for other in team_all-{j}:
            if key in 'AE':
                if not active(9*i-1) or other in actual or not d['hour_k'][i-1,8,other]:
                    continue
                if key=='E' or not log.get(other):
                    permit=False
            elif born[other]<=exit_//9:
                if key=='B':
                    if held[exit_-1,other] or any(z[0]>=exit_ for z in log.get(other,[])):
                        continue
                    if all(d['hour_k'][u//9,u%9,other] for u in range(exit_-1,9*i)):
                        permit=False
                elif key in 'CF':
                    if key=='C' and not held[exit_-1,other]:
                        continue
                    if any(fills[u,other]==-1 for u in range(9*i-1,exit_,-1)):
                        permit=True
        why[j]=1 if permit else 2
        if not permit:
            team.remove(j)
    if p.meeting or team!=old:
        return team
