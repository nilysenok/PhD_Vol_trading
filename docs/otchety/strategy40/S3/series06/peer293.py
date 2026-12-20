import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from daily3 import view


def leaders(f):
    return (f.price[0],f.pace[0]) if f.y else (None,None)


def trigger(d,p,kind,j,at,held,fills):
    x,y=leaders(p)
    before=view(d,p.day-1)
    a,b=leaders(before)
    if x is None or a is None:
        return None
    if kind=='A':
        if b in p.y and y!=b and j in p.y and p.y[j]<1:
            if view(d,at//9).pace[:1]==[b]:
                return b
    elif kind=='B':
        if a==b and x==y and a!=x:
            return x
    elif x!=y and (x,y)==(b,a):
        return 1


def ready(d,p,kind,j,at,mark):
    x,y=leaders(p)
    if kind=='B':
        return mark in p.y and (x,y)!=(mark,mark)
    return y==mark if kind=='A' else x is not None and x==y
