import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def morning(d,t,j):
    op=d['hour_o'][t,0,j]
    cp=d['hour_c'][t,0,j]
    if np.isfinite(op+cp) and op>0 and cp>0 and d['fresh'][t,j]:
        return op.round(12)
    return np.nan


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    w=d['week']
    t=np.flatnonzero(w[:i+1]==w[i])[0]
    if buy>=9*t or not d['fresh'][i,j]:
        return None
    op=morning(d,t,j)
    c=d['c'][t:i+1,j].round(12)
    if key=='A':
        if w[p.day]!=w[i] and c[0]>op>=c[-1]:
            return c[0]
    elif key=='B' and t==i:
        ix=np.flatnonzero(w[:i]==w[i]-1)
        if len(ix) and d['fresh'][ix,j].all() and op<d['c'][ix,j].round(12).min():
            return d['c'][ix[-1],j].round(12)
    elif key=='C' and t+1==i and c[-1]<op:
        other=morning(d,i,j)
        if (c[0]-op)*(c[1]-other)<0:
            return op


def recover(d,p,key,j,sale,level):
    t=p.day-1
    price=d['c'][t,j].round(12)
    return d['fresh'][t,j] and (price>level or (key=='B' and price==level))
