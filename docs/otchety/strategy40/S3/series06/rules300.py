import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from decimal import Decimal
from rules298 import placed
from rules271 import prices


def logunits(a,b):
    return int(round(float(np.log(a/b))*10**12))


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    if not d['fresh'][i,j]:
        return None
    paid=d['hour_o'][t,h,j].round(12)
    last=d['c'][i,j].round(12)
    if key=='C':
        day,slot=divmod(placed(d,p,j,buy),9)
        c=prices(d,day,j,0)
        valid=np.flatnonzero(np.isfinite(c[:slot]))
        if not len(valid):
            return None
        low=min(c[valid].min(),d['hour_o'][day,valid,j].round(12).min())
        prev=paid if t==i else d['c'][i-1,j].round(12)
        if ((t==i or d['fresh'][i-1,j]) and last<low<=prev and c[slot]>low and
                Decimal(str(paid))+Decimal(str(low))>=2*Decimal(str(c[slot]))):
            return low
    elif t<i:
        fee=10**9
        net=logunits(last,paid)-fee
        prior=d['c'][t:i,j][d['fresh'][t:i,j]]
        if key=='A' and len(prior):
            high=prior.max().round(12)
            best=logunits(high,paid)-fee
            if best>0 and 2*net<=best:
                return high
        if key=='B' and d['fresh'][i-1,j] and net<0 and logunits(d['c'][i-1,j].round(12),paid)>fee:
            return paid


def recover(d,p,key,j,sale,level):
    if not d['fresh'][p.day-1,j]:
        return False
    s=d['hour_o'][sale//9,sale%9,j].round(12)
    c=d['c'][p.day-1,j].round(12)
    if key=='B':
        return logunits(c,s)>=10**9+max(0,10**9-logunits(s,level))
    return c>=max(s,level) if key=='A' else c>=level
