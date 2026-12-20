import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def entry(d,p,key,j,buy,held,fills):
    if not p.full[j]:
        return None
    if key=='C':
        better = ~p.base & (p.x>p.x[j]) & (p.y>p.y[j])
        other = p.price[better[p.price]]
        return other[0] if len(other) else None
    if p.day-1<=buy//9:
        return None
    q=frame(d,p.day-1)
    if key=='A':
        if (j in q.price[:3] and j in p.price[:3] and
                j in q.pace[:3] and j not in p.pace[:3]):
            return True
    elif q.lead==j and (p.price[0]==j)!=(p.pace[0]==j):
        return p.price[0]==j


def recover(d,p,key,j,sale,level):
    if not p.full[j]:
        return False
    if key=='A':
        return p.lead==j
    if key=='B':
        return (p.price[0]==j)!=level and (p.pace[0]==j)==level
    return p.full[level] and p.x[j]>p.x[level] and p.y[j]>p.y[level]
