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
        if key=='A':
            prev=False
            permit=True
            for a,z in deals:
                lower=price(z,'o')<price(a,'o')
                if lower and prev:
                    permit=False
                prev=lower
        elif key=='B':
            hi,lo=-np.inf,np.inf
            for q in range(9*i-1,exit_-1,-1):
                if not active(q):
                    break
                v=price(q)
                if math.isfinite(v):
                    hi=max(hi,v)
                    lo=min(lo,v)
            permit=lo<=hi and (hi<min(cost,sale) or lo>max(cost,sale))
        elif key in 'CF':
            move=[]
            for a,z in deals if key=='C' else deals[-1:]:
                for day in range(a//9,z//9+1):
                    first=max(a,9*day)
                    final=min(z,9*day+8)
                    valid=[u for u in range(first,final+1) if math.isfinite(d['hour_o'][day,u%9,j])]
                    if valid:
                        entry_price=price(valid[0],'o')
                        end_price=price(valid[-1],'o' if valid[-1]==z else 'c')
                        move.append(math.log(end_price/entry_price))
            permit=np.round(math.fsum(move),12)>0
        elif key=='E':
            permit=sale>=cost
        else:
            permit=False
        why[j]=1 if permit else 2
        if not permit:
            team.remove(j)
    if p.meeting or team!=old:
        return team
