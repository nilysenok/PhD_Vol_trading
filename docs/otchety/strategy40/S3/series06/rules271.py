import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def prices(d,t,j,a):
    c = d['hour_c'][t,:,j]
    o = d['hour_o'][t,:,j]
    ok = np.isfinite(c+o)&(c>0)&(o>0)&(np.arange(9)>=a)
    return np.where(ok,c,np.nan).round(12)


def entry(d,p,key,j,buy,held,fills):
    t,a = divmod(buy,9)
    if t!=p.day-1:
        return None
    price = d['hour_o'][t,a,j].round(12)
    c = prices(d,t,j,a)
    c = c[np.isfinite(c)]
    if not len(c):
        return None
    if key=='A':
        active = (c<price).all()
    elif len(c)<2:
        return None
    elif key=='B':
        active = price>c[0]>c[1]
    else:
        active = c[0]>price>c[-1]
    return price if active else None


def recover(d,p,key,j,sale,level):
    u,a = divmod(sale,9)
    t = p.day-1
    price = d['hour_o'][u,a,j].round(12)
    c = prices(d,t,j,a if t==u else 0)
    if key=='A':
        return (c>price).all()
    if key=='B':
        return ((c[:-1]>price)&(c[1:]>c[:-1])).any()
    return c[-1]>c[0]>d['hour_o'][t,0,j].round(12)
