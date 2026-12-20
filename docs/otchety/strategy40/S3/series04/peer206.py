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
        def sample(day,a,z):
            return [v for v in range(9*day,9*day+9) if a<=v<=z and math.isfinite(price(v,'o'))]
        if key in 'CF':
            when=sample(exit_//9,0,exit_)[0]
            permit=(when<exit_)==(key=='C')
        else:
            moves,overnight=[],[]
            for left,right in (deals if key in 'BE' else deals[-1:]):
                previous=None
                for day in range(left//9,right//9+1):
                    hours=sample(day,left,right)
                    if not hours:
                        continue
                    initial=price(hours[0],'o')
                    if previous is not None:
                        overnight.append(math.log(initial/previous))
                    previous=price(hours[-1],'o' if hours[-1]==right else 'c')
                    moves.append(math.log(previous/initial))
            intra,total=math.fsum(moves),math.fsum(overnight)
            neg=math.fsum(step for step in overnight if step<0)
            if key in 'BE':
                permit=round(neg,10)==0 or round(intra+(neg if key=='B' else total),10)>0
            else:
                reject=round(intra+total,10)<=0
                if key=='A':
                    reject=round(total,10)>0 and round(intra,10)<=0
                permit=not reject
                for day in range(i-1,exit_//9,-1):
                    valid=sample(day,0,9*i)
                    if valid and round(math.log(price(valid[-1])/price(valid[0],'o')),10)>0:
                        permit=True
                        break
        why[j]=1 if permit else 2
        if not permit:
            team.remove(j)
    if p.meeting or team!=old:
        return team
