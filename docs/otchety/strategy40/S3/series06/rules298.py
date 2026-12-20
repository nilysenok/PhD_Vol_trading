from decimal import Decimal
import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices


def placed(d,p,j,buy):
    by=buy-d['entry_delay']
    ix=[a for a in (by-1,by) if p.orders[a,j]>0 and a+(a%9!=8)==by]
    assert len(ix)==1
    return ix[0]


def entry(d,p,key,j,buy,held,fills):
    t,h=divmod(buy,9)
    if p.day!=t+1+(key=='B'):
        return None
    a=placed(d,p,j,buy)
    q=prices(d,a//9,j,0)[a%9]
    assert np.isfinite(q)
    v=prices(d,t,j,0)
    op=d['hour_o'][t,:,j].round(12)
    if key=='A':
        if (v<q).all() and (op<q).all():
            return q
    elif key=='B':
        diff=Decimal(str(op[h]))-Decimal(str(q))
        if diff>0 and d['fresh'][t+1,j] and Decimal(str(d['c'][t+1,j].round(12)))-Decimal(str(op[h]))<diff:
            return diff
    elif a//9<t:
        old=prices(d,t-1,j,0)[8]
        if np.isfinite(v[0]) and op[0]>old>=v[8]:
            return op[0]


def recover(d,p,key,j,sale,level):
    t,h=divmod(sale,9)
    i=p.day-1
    if key=='A':
        return (prices(d,i,j,h if i==t else 0)>level).any()
    if key=='B':
        level+=Decimal(str(d['hour_o'][t,h,j].round(12)))
        return d['fresh'][i,j] and Decimal(str(d['c'][i,j].round(12)))>=level
    return d['fresh'][i,j] and d['c'][i,j].round(12)>=level
