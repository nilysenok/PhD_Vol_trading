import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices


def ends(d,i,j):
    c=prices(d,i,j,0)
    return c[[0,8]]-d['hour_o'][i,[0,8],j].round(12)


def gap(d,i,j):
    old=prices(d,i-1,j,0)[8]
    op=d['hour_o'][i,0,j].round(12)
    return old,op if np.isfinite(prices(d,i,j,0)[0]) else np.nan


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    if t>=i or d['week'][i]==d['week'][i-1]:
        return None
    if key=='C':
        return True if (ends(d,i,j)<0).all() else None
    old,op=gap(d,i,j)
    if key=='A':
        return old if old>d['hour_o'][t,h,j].round(12)>=op else None
    past=d['c'][t:i,j][d['fresh'][t:i,j]]
    if d['fresh'][i,j] and len(past) and op<old and op<=d['c'][i,j].round(12)<past.min().round(12):
        return True


def recover(d,p,key,j,sale,level):
    t=p.day-1
    if key=='A':
        return d['fresh'][t,j] and d['c'][t,j].round(12)>=level
    if key=='B':
        old,op=gap(d,t,j)
        return t>sale//9 and op>old
    return sale<=9*t and (ends(d,t,j)>0).all()
