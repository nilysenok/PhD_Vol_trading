import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i = p.day
    t,a = divmod(buy,9)
    if i-t!=1+(key=='B') or not d['fresh'][t:i,j].all():
        return None
    cost = d['hour_o'][t,a,j].round(12)
    last = d['c'][t,j].round(12)
    if key=='B':
        o = d['hour_o'][i-1,:,j]
        first = np.flatnonzero(np.isfinite(o)&(o>0))
        if first.size and o[first[0]].round(12)<min(last,cost):
            return last
    elif key=='A':
        if last<cost:
            return cost
    else:
        c = d['hour_c'][t,a:,j]
        usable = c[np.isfinite(c)&(c>0)]
        if len(usable) and last<=cost<usable.max().round(12):
            return usable.max().round(12)


def recover(d,p,key,j,sale,level):
    if not d['fresh'][p.day-1,j]:
        return False
    last = d['c'][p.day-1,j].round(12)
    if key=='A':
        return last>d['hour_o'][sale//9,sale%9,j].round(12)
    return last>=level if key=='B' else last>level
