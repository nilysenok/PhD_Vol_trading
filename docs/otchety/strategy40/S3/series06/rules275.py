import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def edge(d,u,v,j):
    o = d['hour_o'][u:v,0,j].round(12)
    c = d['hour_c'][u:v,8,j].round(12)
    return o,c,np.isfinite(o+c)&(o>0)&(c>0)


def entry(d,p,key,j,buy,held,fills):
    t,a = divmod(buy,9)
    if t+2>p.day:
        return None
    o,c,ok = edge(d,t,p.day,j)
    if not ok[-2:].all():
        return None
    o[0] = d['hour_o'][t,a,j].round(12)
    if key=='A':
        if c[-2]>o[-2]>o[-1]:
            return c[-2]
    elif key=='B':
        if o[-1]>c[-2]>c[-1]:
            return c[-2]
    else:
        losses = ok[1:]&ok[:-1]&(o[1:]<c[:-1])&(c[1:]<o[1:])
        if losses[-1] and losses.sum()==2:
            return c[-2]


def recover(d,p,key,j,sale,level):
    o,c,ok = edge(d,p.day-2,p.day,j)
    if key=='A':
        return np.isfinite(c[1]) and c[1]>level
    if not ok.all() or p.day-1<=sale//9:
        return False
    if key=='B':
        return o[1]>c[0]
    return (o[1]-c[0])*(c[1]-o[1])<0 and c[1]>c[0]
