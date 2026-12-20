import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from decimal import Decimal
from peer271 import seen


def ticks(x,y):
    return round(np.log(x/y).item()*1_000_000_000_000)


def trigger(d,p,kind,j,at,held,fills):
    start=at//9
    day=p.day-1
    if not d['fresh'][day,j]:
        return None
    price=np.round(d['hour_o'].reshape(-1,17)[at,j],12)
    val=lambda i:np.round(d['c'][i,j],12)
    if kind=='C':
        u=np.nonzero(p.orders[:at,j]>0)[0][-1]
        assert u+d['entry_delay']+(u%9!=8)==at
        r,h=divmod(u,9)
        view=seen(d,r,j,0)
        bars=[min(c,np.round(d['hour_o'][r,a,j],12)) for a,c in view.items() if a<h]
        if bars:
            low=min(bars)
            q=Decimal(str(view[h]))
            if Decimal(str(price))-q>=q-Decimal(str(low))>0 and val(day)<low:
                if start==day or (d['fresh'][day-1,j] and val(day-1)>=low):
                    return low
    elif start<day:
        fee=1_000_000_000
        x=ticks(val(day),price)
        if kind=='A':
            prior=max((val(i) for i in range(start,day) if d['fresh'][i,j]),default=None)
            if prior is not None and ticks(prior,price)>fee and 2*x<=ticks(prior,price)+fee:
                return prior
        elif x<fee and d['fresh'][day-1,j] and ticks(val(day-1),price)>fee:
            return price


def ready(d,p,kind,j,at,mark):
    t=p.day-1
    if not d['fresh'][t,j]:
        return False
    now=np.round(d['c'][t,j],12)
    op=np.round(d['hour_o'].reshape(-1,17)[at,j],12)
    if kind=='B':
        gain=ticks(now,op)
        return gain>=10**9 and gain+ticks(op,mark)>=2*10**9
    return now>=mark and (kind!='A' or now>=op)
