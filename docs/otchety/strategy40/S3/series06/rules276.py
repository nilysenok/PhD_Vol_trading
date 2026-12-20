import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices


def frame(d,p,j,at):
    t = p.day-1
    c = prices(d,t,j,max(0,at-9*t))
    o = np.where(np.isfinite(c),d['hour_o'][t,:,j],np.nan).round(12)
    ix = np.flatnonzero(np.isfinite(o))
    if len(ix):
        return o,c,o[ix[0]],c[ix[-1]]


def entry(d,p,key,j,buy,held,fills):
    data = frame(d,p,j,buy)
    if data is None:
        return None
    o,c,start,last = data
    if key=='A':
        loc = np.flatnonzero((c[:-1]>start)&(o[1:]<start))
        if loc.size:
            return c[loc[0]]
    if key=='B':
        neg = c[:-1]>o[1:]
        if last>start and (neg[:-1]&neg[1:]).any():
            return start
    if key=='C' and np.isfinite(c[6:]).all() and c[6]>start>=c[8]:
        return start


def recover(d,p,key,j,sale,level):
    data = frame(d,p,j,sale)
    if data is None:
        return False
    o,c,start,last = data
    if key=='A':
        return (c>level).any()
    if key=='B':
        return np.isfinite(c).all() and (c[:-1]<=o[1:]).all()
    return c[6]<=start<c[8] and c[6]<c[7]<c[8]
