import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules278 import source


def flip(d,p,j,at,reverse):
    i = p.day-1
    if at//9>=i:
        return False
    t,_,c = source(d,at,p.day,j)
    c = c.round(12)
    prev,cur = c[t<9*i],c[t>=9*i]
    if not len(prev) or not len(cur) or cur.min()>=prev.min() or cur.max()<=prev.max():
        return False
    return (cur.argmin()<cur.argmax())==reverse


def entry(d,p,key,j,buy,held,fills):
    if key=='C':
        return 1 if flip(d,p,j,buy,False) else None
    t = p.day-3
    if t<buy//9 or not d['fresh'][t:p.day,j].all():
        return None
    x,y,z = d['c'][t:p.day,j].round(12)
    if key=='A' and z<x<y:
        return y
    if key=='B' and y<z<x:
        return x


def recover(d,p,key,j,sale,level):
    if key=='C':
        return flip(d,p,j,sale,True)
    return d['fresh'][p.day-1,j] and d['c'][p.day-1,j].round(12)>level
