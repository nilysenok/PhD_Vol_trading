import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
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
        permit=False
        seen=False
        previous=None
        top=max(price(u) for u in range(entry,exit_) if math.isfinite(price(u)))
        for u in range(exit_,9*i):
            c=price(u)
            if not math.isfinite(c):
                continue
            if key=='A':
                if not active(u):
                    seen=False
                elif not active(u-1):
                    seen=True
                elif seen and c>=cost:
                    permit=True
            if key=='B' and previous is not None and previous<sale<=c:
                permit=True
            if key in 'CF':
                if c>max(cost,sale) and (seen or key=='F'):
                    permit=True
                if min(cost,sale)<=c<=max(cost,sale):
                    seen=True
            if key=='D' and c>top:
                permit=True
            previous=c
            if permit:
                break
        why[j]=1 if permit else 2
        if not permit:
            team.remove(j)
    if p.meeting or team!=old:
        return team
