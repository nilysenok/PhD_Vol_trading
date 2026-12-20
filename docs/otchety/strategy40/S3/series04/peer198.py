import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    calendar=s.setdefault('calendar',{})
    calendar[i-1]=p.prev
    memory=s.setdefault('pending',{})
    for bar,j in zip(*np.nonzero(fills[-9:])):
        t=9*(i-1)+bar
        if fills[t,j]==1:
            memory.pop(j,None)
            continue
        enter=int(np.flatnonzero(fills[:t,j]==1)[-1])
        removed=next((9*q for q in range(enter//9+1,i) if j not in calendar[q]),t)
        own=not d['hour_k'][:i,:,j].ravel()[enter:removed].all()
        memory[j]=[enter,t,removed,2 if own else 1,False]
    team=p.base.copy()
    for j in list(memory):
        rec=memory[j]
        if j not in p.base:
            if rec[4]:
                del memory[j]
            continue
        rec[4]=True
        buy,sell,loss,reason,_=rec
        if reason==2 and key!='D':
            continue
        z=d['hour_k'][:i,:,j].ravel()
        permit=False
        if key=='A':
            limit=next((t for t in range(loss//9,i) if j in calendar[t]),i)
            permit=any(not z[9*t:9*t+9].any() and np.isfinite(d['hour_o'][t,:,j]).all()
                       for t in range(loss//9,limit))
        elif key=='B' and z[loss:].all():
            prices = d['hour_c'][:i,:,j].ravel()
            peak=max(v for v in prices[buy:sell] if math.isfinite(v))
            permit=np.round(prices[-1],12)>np.round(peak,12)
        elif key in 'CDF':
            since=9*(sell//9+1) if key=='C' else sell
            permit=any(not z[t-1] and z[t] and math.isfinite(d['hour_o'][t//9,t%9,j])
                       for t in range(since,i*9))
        why[j]=reason
        if not permit:
            team.remove(j)
            why[j]+=2
    if p.meeting or team!=old:
        return team
