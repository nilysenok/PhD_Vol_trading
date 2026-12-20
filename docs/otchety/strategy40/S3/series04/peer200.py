import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    hist=s.setdefault('past',[])
    hist.append(p.prev)
    z=d['hour_k'][i-1]
    active=set(np.where(z[8])[0])
    if p.meeting:
        s.clear()
        s['past']=hist
        return p.base
    if 'saved' not in s:
        pool=[]
        for j in p.prev-actual:
            if -1 not in fills[-9:,j]:
                continue
            t=np.flatnonzero(fills[:,j]<0)[-1]
            b=np.flatnonzero(fills[:t,j]>0)[-1]
            if all(j in names for names in hist[-(i-b//9):]):
                pool.append((t,j,b))
        if not pool:
            return None
        t,j,b=min(pool)
        s['saved']=(i,j,b,t)
        if key=='C':
            for q in range(b,t+1):
                names=sorted(set(np.flatnonzero(p.denied[q]))&active-{j})
                free=[m for m in names if 1 not in fills[q:,m]]
                if free:
                    s['priority']=free[0]
                    break
    if 'restored' in s:
        return None
    day,name,b,t=s['saved']
    team=p.base-{name}
    why[name]=1 if i==day else 2
    if key=='E':
        return team if old!=team else None
    if key=='A':
        def price(u):
            return np.round(d['hour_c'][u//9,u%9,name],12)
        maximum=max(price(u) for u in range(b,t) if math.isfinite(price(u)))
        restore=any(price(u)>=maximum and z[u%9,name] for u in range(max(t,9*i-9),9*i))
    elif key=='C' and 'priority' in s:
        w=s['priority']
        restore=w not in active or 1 in fills[day*9:,w]
        if not restore:
            team.add(w)
            why[w]=4
    else:
        restore=name in active
    if restore:
        s['restored']=True
        why[name]=5
        return p.base
    if key in 'BF':
        if 'candidate' in s:
            if s['candidate'] not in active:
                s['candidate']=None
        else:
            hits=[]
            for j in active&p.passed-p.base:
                if not d['fresh'][i-1,j]:
                    continue
                yesterday=d['hour_c'][i-2,:,j]
                before=d['hour_k'][i-2,-1,j]
                for u,val in enumerate(z[:,j]):
                    if val and not before:
                        if key=='F' or all(d['hour_c'][i-1,u,j]>v for v in yesterday):
                            hits.append((u,j))
                    before=val
            if hits:
                s['candidate']=min(hits)[1]
                why[s['candidate']]=3
        if s.get('candidate') is not None:
            team.add(s['candidate'])
    return team if old!=team else None
