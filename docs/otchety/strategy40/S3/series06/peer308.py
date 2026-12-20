import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.raw=key
    if p.init or p.meeting:
        s['recent']=p.day
    p.council=s.setdefault('reference',{})
    p.council[p.day]=s['recent']
    policy=dict(zip('DEFGIJ','ABCDEF')).get(key,key)
    return act(d,p,policy,s,old,held,fills,why,trigger,ready)


from daily3 import view


def trigger(d,p,kind,j,at,held,fills):
    y=p.day-1
    paid=at//9
    if paid>=y or not all(d['fresh'][u,j] for u in (y-1,y)):
        return
    def close(t,q=j):
        return np.round(d['c'][t,q],12)
    cost=np.round(d['hour_o'][divmod(at,9)][j],12)
    if kind=='A':
        before=view(d,y).first
        if close(y)<=cost<close(y-1):
            if p.raw=='D' or (j in p.first and j in before and p.first.index(j)>before.index(j)):
                return max(close(t) for t in range(paid,p.day) if d['fresh'][t,j])
    elif kind=='B':
        if len(p.base)!=3 or not d['passed'][y-1,j] or j in p.passed:
            return
        names=p.base-{j}
        if all(d['fresh'][t,q] for q in names for t in (y-1,y)):
            if p.raw=='E' or (close(y)<close(y-1) and all(close(y,q)>close(y-1,q) for q in names)):
                return names
    else:
        u=p.council[paid]-1
        if d['fresh'][u,j] and close(y)<close(u)<=close(y-1):
            if p.raw=='F' or next((t for t in range(paid+1,p.day)
                    if np.count_nonzero(d['k'][t])<np.count_nonzero(d['k'][t-1])),None)==y:
                return cost


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if not d['fresh'][t,j]:
        return False
    c=np.round(d['c'][t,j],12)
    if kind=='C':
        return np.round(np.log(c/mark),12)>.001
    if kind=='A':
        return c>mark
    def ratio(q):
        return np.round(np.round(d['c'][t,q],12)/np.round(d['c'][t-1,q],12),12)
    return all(d['fresh'][i,q] for i in (t,t-1) for q in mark|{j}) and all(ratio(j)>ratio(q) for q in mark)
