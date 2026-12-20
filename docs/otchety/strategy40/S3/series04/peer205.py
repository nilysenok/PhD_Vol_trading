import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    changes=s.setdefault('pub',[(i-1,p.prev.copy())])
    if p.meeting:
        changes.append((i,p.base.copy()))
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
        day=exit_//9
        def members(u):
            return next(basket for stamp,basket in reversed(changes) if stamp<=u)
        neighbors=members(day)-{j}
        following=[(z,snapshot) for z,snapshot in changes if z>day]
        if key=='A':
            permit=any(snapshot!=members(day) for _,snapshot in following)
        elif key=='B':
            u=9*i
            while u>exit_-1 and active(u-1):
                u-=1
            permit=(len(neighbors)==2 and exit_<=u<9*i and
                    all(neighbors<=snapshot for z,snapshot in following if z<=u//9))
        elif key=='C':
            high=None
            permit=False
            for u in range(exit_,9*i):
                value=price(u)
                if not math.isfinite(value):
                    continue
                if high is not None and value>high and neighbors-members(u//9):
                    permit=True
                    break
                high=value if high is None else max(high,value)
        elif key=='E':
            permit=bool(following)
        else:
            permit=key=='F' and any(neighbors-snapshot for _,snapshot in following)
        why[j]=1 if permit else 2
        if not permit:
            team.remove(j)
    if p.meeting or team!=old:
        return team
