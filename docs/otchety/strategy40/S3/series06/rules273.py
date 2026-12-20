import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices


def entry(d,p,key,j,buy,held,fills):
    t,a = divmod(buy,9)
    i = p.day-1
    value = d['hour_o'][t,a,j].round(12)
    if key=='B':
        c = d['c'][t:i,j].round(12)
        if ((c>value)&d['fresh'][t:i,j]).any() and d['fresh'][i,j] and d['c'][i,j].round(12)<=value:
            return value
        return None
    points = prices(d,i,j,a if t==i else 0)
    signs = np.sign(points-value)
    signs = signs[np.isfinite(signs)&(signs!=0)]
    if key=='C':
        return value if (np.diff(signs)!=0).sum()>=2 else None
    if len(signs) and signs[0]<0:
        q = d['hour_c'][t:i,:,j].ravel()[a:].round(12)
        if not (np.isfinite(q)&(q>0)&(q!=value)).any():
            return value


def recover(d,p,key,j,sale,level):
    i = p.day-1
    if key=='C':
        return sale<=9*i and (prices(d,i,j,0)>level).all()
    return d['fresh'][i,j] and d['c'][i,j].round(12)>level
