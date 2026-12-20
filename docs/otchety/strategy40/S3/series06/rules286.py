import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.hist = s.setdefault('days',{})
    p.hist[p.day] = p.base.copy()
    p.fills,p.held = fills,held
    return apply(d,p,key,s.setdefault('breaks',{}),old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    group=np.flatnonzero(held[-1])
    if len(group)!=(2 if key=='B' else 3) or not (p.base[group]&d['fresh'][i,group]).all():
        return None
    cols=np.r_[j,group[group!=j]]
    at=np.array([np.flatnonzero(fills[:,k]>0)[-1] for k in cols])
    last=at.max()
    prices=d['c'][i,cols]
    if key=='A':
        t,h=divmod(last,9)
        op=d['hour_o'][t,h,cols]
        if np.isfinite(op+d['hour_c'][t,h,cols]).all() and (op>0).all():
            gain=(prices/op).round(12)
            if gain[0]<gain[1:].min():
                return cols,op
    elif key=='B':
        if last//9<i and d['fresh'][i-1,cols].all():
            delta=prices.round(12)-d['c'][i-1,cols].round(12)
            if delta[0]<0<delta[1]:
                return cols
    elif at[0]>at[1:].max():
        op=d['hour_o'][at//9,at%9,cols].round(12)
        delta=prices.round(12)-op
        if delta[0]<0<delta[1:].min():
            return p.day,cols[1:],op[0]


def recover(d,p,key,j,sale,level):
    t=p.day-1
    if key=='A':
        cols,op=level
        gain=(d['c'][t,cols]/op).round(12)
        return d['fresh'][t,cols].all() and gain[0]>gain[1:].min()
    if key=='B':
        return (d['fresh'][t-1:t+1,level].all() and
                (np.diff(d['c'][t-1:t+1,level].round(12),axis=0)>0).all())
    start,names,price=level
    return (d['fresh'][t,j] and d['c'][t,j].round(12)>price
            and all(p.hist[x][names].all() for x in range(start,p.day+1)))
