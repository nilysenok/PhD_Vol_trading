"""One-sided observations ending before decision day i, with two independent reductions."""
import math
import numpy as np


def bars(d,i,start):
    assert 0<start<i
    before = d['hour_c'][start-1:i-1,8,:]
    gap = d['hour_o'][start:i,0,:]
    close = d['hour_c'][start:i,8,:]
    available = np.isfinite(before)&np.isfinite(gap)&np.isfinite(close)
    return np.where(available,np.log(gap/before),np.nan),np.where(available,np.log(close/gap),np.nan)


def walk(d,i,start,j):
    assert 0<start<i
    g,u = [],[]
    for t in range(start,i):
        prior = d['hour_c'][t-1,8,j]
        opening = d['hour_o'][t,0,j]
        closing = d['hour_c'][t,8,j]
        if not math.isfinite(prior+opening+closing):
            return None
        g.append(math.log(opening/prior))
        u.append(math.log(closing/opening))
    return g,u


def leaders(p,d):
    a,b = bars(d,p.day,p.day-5)
    valid = np.flatnonzero(p.valid&np.isfinite(a+b).all(0))
    x,y = np.sum(a,axis=0),np.sum(b,axis=0)
    return tuple(valid[np.argmax(z[valid].round(12))] if len(valid) else None for z in (x,y,x+y))


def order(p,d):
    cells = {}
    for j in sorted(p.first):
        path = walk(d,p.day,p.day-5,j)
        if path:
            g,u = map(sum,path)
            cells[j] = g,u,g+u
    return tuple(max(cells,key=lambda j:round(cells[j][i],12),default=None) for i in range(3))
