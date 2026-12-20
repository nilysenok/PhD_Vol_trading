import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    p.raw=key
    policy=dict(zip('DEFGIJ','ABCDEF')).get(key,key)
    return act(d,p,policy,s,old,held,fills,why,trigger,ready)


def rank(d,i,j):
    x=np.round(d['hh'][i],12)
    if d['fresh'][i,j] and np.isfinite(x[j]) and x[j]>0:
        return 1+sum(d['fresh'][i,u] and np.isfinite(v) and (v>x[j] or (v==x[j] and u<j)) for u,v in enumerate(x))


def trigger(d,p,kind,j,at,held,fills):
    t=at//9
    y=p.day-1
    if t>=y or not d['fresh'][y,j]:
        return
    close=np.round(d['c'][y,j],12)
    if kind=='A':
        if d['fresh'][t,j] and np.round(d['c'][t,j],12)>close:
            return 0
    elif d['fresh'][y-1,j]:
        prior=np.round(d['c'][y-1,j],12)
        if kind=='B':
            a,b=rank(d,y-1,j),rank(d,y,j)
            if close>prior and a and b and a<b:
                return a,close
        elif np.isfinite(d['hour_c'][y,0,j]):
            v=np.round(d['hour_o'][y,0,j],12)
            u=np.round(d['hour_o'][divmod(at,9)][j],12)
            if v!=u and prior>=max(u,v) and close<min(u,v):
                return min(u,v),max(u,v)


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    def close(i):
        return np.round(d['c'][i,j],12) if d['fresh'][i,j] else -np.inf
    if kind=='A':
        paid=np.round(d['hour_o'][divmod(at,9)][j],12)
        if p.raw=='D':
            return close(t)>paid
        return at//9<t and paid<close(t-1)<close(t)
    one=p.raw in 'EF'
    if not one and not (close(t)>mark[1] if kind=='B' else close(t)>=mark[1]):
        return False
    if kind=='B':
        return any((rank(d,i,j) or 18)<=mark[0] for i in range(at//9,t+int(one)))
    return any(close(i)>=mark[0] for i in range(at//9,t+int(one)))
