import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.raw=key
    policy=dict(zip('DEFGIJ','ABCDEF')).get(key,key)
    return act(d,p,policy,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    yesterday=p.day-1
    if not d['fresh'][yesterday,j]:
        return
    if kind=='C':
        if len(p.base)==3 and p.base.issubset(p.first) and p.x[j]<min(p.x[u] for u in p.base-{j}):
            return p.base-{j},{u for u in p.first if u not in p.base and p.x[u]<p.x[j]}
        return
    paid=np.round(d['hour_o'][divmod(at,9)][j],12)
    last=np.round(d['c'][yesterday,j],12)
    if kind=='B':
        if last<paid and j in p.passed:
            return paid
        return
    close=[np.round(d['c'][u,j],12) for u in range(at//9,p.day) if d['fresh'][u,j]]
    if any(v>last for v in close):
        return min(close+[paid]),max(close)


def ready(d,p,kind,j,at,mark):
    from daily3 import view
    y=p.day-1
    if not d['fresh'][y,j]:
        return False
    if p.raw not in 'DEF':
        for t in range(at//9,p.day):
            if not d['fresh'][t,j]:
                continue
            if kind=='A' and np.round(d['c'][t,j],12)<mark[0]:
                return False
            if kind=='B' and not d['passed'][t,j]:
                return False
            if kind=='C':
                q=view(d,t+1)
                if j in q.first and any(q.x[u]>q.x[j] for u in mark[1].intersection(q.first)):
                    return False
    if kind=='C':
        return j in p.first and all(u in p.first and p.x[j]>=p.x[u] for u in mark[0])
    return np.round(d['c'][y,j],12)>=(mark[1] if kind=='A' else mark)
