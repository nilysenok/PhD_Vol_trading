import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.chain=s.setdefault('history',{})
    for j in list(p.chain):
        if j not in p.base or False in d['hour_k'][p.day-1,:,j]:
            p.chain.pop(j)
    policy=dict(zip('DEFGIJ','ABCDEF')).get(key,key)
    answer=act(d,p,policy,s,old,held,fills,why,trigger,ready)
    for j in p.base:
        if why[j]==3:
            sales=np.where(fills[:,j]==-1)[0]
            p.chain[j].append(('exit',sales[-1]))
            if key in 'ABCGIJ':
                del s['blocks'][j]
    return answer


def trigger(d,p,kind,j,at,held,fills):
    start,h=divmod(at,9)
    day=p.day-1
    if not d['fresh'][day,j]:
        return None
    value=np.round(d['c'][day,j],12)
    op=np.round(d['hour_o'][start,h,j],12)
    path=p.chain.get(j,[])
    origin=path[0][1] if path else at
    if kind=='A':
        if start!=day or value>=op:
            return None
    elif kind=='B':
        if day==start:
            if value>=op:
                return None
        elif not (np.isfinite(d['hour_c'][day,0,j]) and np.round(d['hour_o'][day,0,j],12)>value):
            return None
    else:
        target=np.round(d['hour_o'].reshape(-1,17)[origin,j],12)
        if day<=start or not d['fresh'][day-1,j] or value>target:
            return None
        if np.round(d['c'][day-1,j],12)<=target:
            return None
    if path:
        assert path[-1][0]=='exit' and path[-1][1]<at
    p.chain.setdefault(j,[]).append(('buy',at))
    return day


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if not d['fresh'][t,j]:
        return False
    val=np.round(d['c'][t,j],12)
    path=p.chain[j]
    first=path[0][1]
    if kind=='C':
        return all(val>np.round(d['c'][i,j],12) for i in range(first//9,mark+1) if d['fresh'][i,j])
    price=lambda u:np.round(d['hour_o'].reshape(-1,17)[u,j],12)
    if val<price(path[-1][1]):
        return False
    if len(path)==1:
        return True
    if kind=='A':
        return False
    return price(at)>=price(path[-2][1]) or val>=price(first)
