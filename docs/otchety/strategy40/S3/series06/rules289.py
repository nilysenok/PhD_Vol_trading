import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    k=d['hour_k'][i-1:i+1,8]
    if key=='A':
        trio=np.flatnonzero(held[-10])
        if len(trio)==3 and j in trio and k[0,trio].all() and k[1,trio].sum()==1:
            return trio
    elif key=='B':
        if k[0].sum()>=9>k[1].sum() and d['fresh'][i-1:i+1,j].all():
            if d['c'][i,j].round(12)<d['c'][i-1,j].round(12):
                return True
    else:
        t,h=divmod(buy,9)
        if not d['fresh'][i,j] or d['c'][i,j].round(12)>=d['hour_o'][t,h,j].round(12):
            return None
        pool=~p.base
        if d['fresh'][i-2:i+1,pool].all():
            growth=(np.diff(d['c'][i-2:i+1,pool].round(12),axis=0)>0)&k[:,pool]
            if growth[0].any() and not growth[1].any():
                return pool


def recover(d,p,key,j,sale,level):
    t=p.day-1
    k=d['hour_k'][t,8]
    if key=='A':
        return (k[level]&d['fresh'][t,level]).all()
    up=(d['c'][t].round(12)>d['c'][t-1].round(12))&d['fresh'][t-1:t+1].all(0)
    if key=='B':
        return up[j] and k.sum()>=9
    return (up&level&~p.base&k).any()
