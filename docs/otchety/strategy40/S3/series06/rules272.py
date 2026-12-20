import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices


def entry(d,p,key,j,buy,held,fills):
    t,a = divmod(buy,9)
    if t!=p.day-2:
        return None
    prior = prices(d,t,j,a)
    prior = prior[np.isfinite(prior)]
    c = prices(d,t+1,j,0)
    if not len(prior) or not np.isfinite(c).all():
        return None
    if key=='A':
        opened = d['hour_o'][t+1,0,j].round(12)
        if c[-1]<min(opened,prior[-1]):
            return max(opened,prior[-1])
    if key=='B' and prior.min()<=c.min()<=c.max()<=prior.max():
        return prior.max()
    if key=='C' and 1<=c.argmax()<=6 and c[6]>c[7]>c[8]:
        return c.max()


def recover(d,p,key,j,sale,level):
    if not d['fresh'][p.day-1,j]:
        return False
    last = d['c'][p.day-1,j].round(12)
    return last>=level if key=='A' else last>level
