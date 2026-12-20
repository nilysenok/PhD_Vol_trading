import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t=buy//9
    if not len(p.pace):
        return None
    q=frame(d,i)
    if not len(q.pace):
        return None
    if key=='A':
        z=q.pace[0]
        if z!=p.pace[0] and p.full[z] and p.y[j]<1:
            orig=frame(d,t)
            if len(orig.pace) and orig.pace[0]==z:
                return z
    elif key=='B':
        if q.lead is not None and p.lead is not None and p.lead!=q.lead:
            return p.lead
    elif q.lead is None and p.price[0]==q.pace[0] and p.pace[0]==q.price[0]:
        return True


def recover(d,p,key,j,sale,level):
    if not len(p.price):
        return False
    if key=='A':
        return p.pace[0]==level
    if key=='B':
        return p.full[level] and p.lead!=level
    return p.lead is not None
