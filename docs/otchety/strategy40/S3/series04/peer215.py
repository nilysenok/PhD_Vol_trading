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
    team=p.base.copy()
    if key=='D':
        team=set(order[:2])
    elif key in 'AE':
        if p.init or p.meeting:
            s.pop('queued',None)
            available=[q for q in order if q not in actual and d['hour_k'][i-1,-1,q]]
            if len(available)>1:
                first,*behind=available
                s['queued']=first,behind
                why[first]=1
        elif 'queued' in s:
            j,_=s['queued']
            whole=held[-10,j] and not any(fills[-9:,j]) and all(math.isfinite(x) for x in d['hour_o'][i-1,:,j])
            if whole and (key=='E' or round(d['hour_c'][i-1,8,j],12)>round(d['hour_o'][i-1,0,j],12)):
                del s['queued']
                why[j]=3
        if 'queued' in s:
            team.difference_update(s['queued'][1])
            for q in s['queued'][1]:
                why[q]=2
    elif len(active)==2 and len(team)==3:
        x,y=sorted(active)
        q,=team-active
        def birth(j):
            return next(t for t in range(9*i-1,-1,-1) if fills[t,j]==1)
        t=birth(x)
        if t==birth(y):
            permit=False
            if key=='B':
                if all(d['fresh'][i-1,j] for j in active):
                    returns=[round(d['c'][i-1,j],12)/round(d['hour_o'][t//9,t%9,j],12) for j in active]
                    permit=round(math.log(math.prod(returns)),10)>.001
            else:
                for day in range(i-1,t//9,-1):
                    if not all(math.isfinite(d['hour_o'][day,u,j]) for j in active for u in range(9)):
                        continue
                    moves=[round(d['hour_c'][day,8,j],12)-round(d['hour_o'][day,0,j],12) for j in active]
                    if key=='F' or min(moves)<0<max(moves):
                        permit=True
                        break
            why[q]=3 if permit else 2
            if not permit:
                team.remove(q)
    if p.meeting or p.init or team!=old:
        return team
