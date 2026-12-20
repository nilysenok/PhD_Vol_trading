import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def trigger(d,p,kind,j,at,held,fills):
    t=p.day-1
    first,h=divmod(at,9)
    if not d['fresh'][t,j]:
        return None
    value=lambda z:np.round(d['c'][z,j],12)
    obs=seen(d,t,j,h if first==t else 0)
    if kind=='A' and 8 in obs and len(obs)>1:
        if obs[8]>=np.round(d['hour_o'][t,8,j],12) or any(x<=obs[8] for z,x in obs.items() if z<8):
            return None
        return first,h,max(value(i) for i in range(first,p.day) if d['fresh'][i,j])
    if first==t:
        return None
    if kind=='B' and d['fresh'][first,j] and value(t)<value(first):
        return t
    if kind=='C' and 0 in obs and 8 in obs:
        op=np.round(d['hour_o'][t,0,j],12)
        if obs[0]>op and obs[8]<op:
            return t


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    s=np.round(d['hour_o'].reshape(-1,17)[at,j],12)
    fresh=d['fresh'][t,j]
    c=lambda i:np.round(d['c'][i,j],12)
    if kind=='A':
        day,h,high=mark
        buy=np.round(d['hour_o'][day,h,j],12)
        if not fresh:
            return False
        if np.round(np.log(s/buy),12)<=.001:
            return np.round(np.log(c(t)/buy),12)>=.001
        return high<=c(t)
    if kind=='B':
        if s<c(mark):
            return t*9>at and fresh and d['fresh'][t-1,j] and c(t-1)<c(t)
        return True
    obs=seen(d,mark,j,0)
    return obs[8]<s or (fresh and obs[0]<=c(t))
