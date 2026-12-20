import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    i=p.day-1
    start=i
    while start>0 and d['week'][start-1]==d['week'][i]:
        start-=1
    if start<=at//9 or not d['fresh'][i,j]:
        return None
    def bar(x):
        a,b=d['hour_o'][x,0,j],d['hour_c'][x,0,j]
        if all(np.isfinite([a,b])) and min(a,b)>0 and d['fresh'][x,j]:
            return np.round(a,12),np.round(d['c'][x,j],12)
    first=bar(start)
    if not first:
        return None
    op,cp=first
    if kind=='B' and i==start:
        n=i-1
        while n>=0 and d['week'][n]+1==d['week'][i]:
            if not d['fresh'][n,j] or op>=np.round(d['c'][n,j],12):
                return None
            n-=1
        if n<i-1:
            return np.round(d['c'][i-1,j],12)
    if kind=='A' and d['week'][p.day]>d['week'][i] and cp>op:
        if np.round(d['c'][i,j],12)<=op:
            return cp
    if kind=='C' and i-start==1 and bar(i):
        a,b=bar(i)
        if b<op and ((cp<op and a<b) or (cp>op and a>b)):
            return op


def ready(d,p,kind,j,at,mark):
    if not d['fresh'][p.day-1,j]:
        return False
    price=np.round(d['c'][p.day-1,j],12)
    return price>=mark if kind=='B' else price>mark
