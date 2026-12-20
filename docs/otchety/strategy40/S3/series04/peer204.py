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
        if key in 'CF':
            friends={q:log[q][-1][1] for q in (p.base&p.prev)-actual
                     if log.get(q) and log[q][-1][1]//9==exit_//9}
            permit=j==min(friends)
            if key=='C' and len(friends)>1:
                maxima={q:-math.inf for q in friends}
                permit=False
                for day in range(exit_//9,i):
                    improved=set()
                    for q in friends:
                        for r in range(9):
                            if 9*day+r<friends[q]:
                                continue
                            mark=round(d['hour_c'][day,r,q],12)
                            if mark>maxima[q]:
                                if math.isfinite(maxima[q]):
                                    improved.add(q)
                                maxima[q]=mark
                    if len(improved)==1 and day>exit_//9:
                        permit=j in improved
                        break
        else:
            at=9*i
            while at>exit_-1 and active(at-1):
                at-=1
            permit=exit_<=at<9*i
            if permit and key!='D':
                owners=set(np.flatnonzero(held[exit_-1]))-{j}
                permit=key=='A'
                for q in owners:
                    def read(z):
                        return d['hour_k'][z//9,z%9,q]
                    if key=='A':
                        if any(read(z) and not read(z-1) for z in range(9*(at//9),9*(at//9+1))):
                            permit=False
                    else:
                        ready=key=='E'
                        for z in range(at+1,9*i):
                            if read(z-1) and not read(z):
                                ready=True
                            if ready and read(z) and not read(z-1):
                                permit=True
        why[j]=(1 if permit else 2)+(2 if key in 'CF' and len(friends)>1 else 0)
        if not permit:
            team.remove(j)
    if p.meeting or team!=old:
        return team
