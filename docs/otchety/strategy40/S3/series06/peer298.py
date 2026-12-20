from decimal import Decimal
import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def trigger(d,p,kind,j,at,held,fills):
    t=at//9
    if p.day-t!=(2 if kind=='B' else 1):
        return None
    ix=np.nonzero(p.orders[:at,j]>0)[0][-1]
    assert ix+d['entry_delay']+(ix%9<8)==at
    val=seen(d,ix//9,j,0)[ix%9]
    c=seen(d,t,j,0)
    opening=lambda a:np.round(d['hour_o'][t,a,j],12)
    if kind=='A':
        if len(c)==9 and all(max(opening(h),v)<val for h,v in c.items()):
            return val
    elif kind=='B':
        paid=opening(at%9)
        if paid>val and d['fresh'][t+1,j]:
            target=2*Decimal(str(paid))-Decimal(str(val))
            if Decimal(str(np.round(d['c'][t+1,j],12)))<target:
                return paid,val
    elif ix<9*t and 0 in c and 8 in c:
        prev=seen(d,t-1,j,0)
        if 8 in prev and c[8]<=prev[8]<opening(0):
            return opening(0)


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if kind=='A':
        return any(v>mark for a,v in seen(d,t,j,0).items() if t*9+a>=at)
    if not d['fresh'][t,j]:
        return False
    last=np.round(d['c'][t,j],12)
    if kind=='C':
        return last>=mark
    sale=np.round(d['hour_o'].reshape(-1,17)[at,j],12)
    return Decimal(str(last))-Decimal(str(sale))>=Decimal(str(mark[0]))-Decimal(str(mark[1]))
