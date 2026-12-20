import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from decimal import Decimal


def units(x):
    return int(Decimal(str(x.round(12)))*10**12)


def entry(d,p,key,j,buy,held,fills):
    t,h=divmod(buy,9)
    if p.day-t<2 or not d['fresh'][t:p.day,j].all():
        return None
    paid=units(d['hour_o'][t,h,j])
    v=np.array([paid]+[units(a) for a in d['c'][t:p.day,j]])
    steps=np.diff(v)
    if key=='A':
        if steps[-1]<min(steps[:-1].min(),0) and 0<steps[-2]<=-steps[-1]:
            return 0
    elif key=='B':
        high=v[1:-1].max()
        if high-v[-1]>steps[0]>0:
            return int(high+v[-1])
    elif len(steps)>2 and steps[-2:].max()<0 and -steps[-2:].sum()>steps[:-2].max()>0:
        return int(v[-3]-v[-1])


def recover(d,p,key,j,sale,level):
    if not d['fresh'][p.day-1,j]:
        return False
    value=units(d['c'][p.day-1,j])
    if key=='B':
        return 2*value>level
    return value-units(d['hour_o'][sale//9,sale%9,j])>level
