import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.log=s.setdefault('log',[])
    new=apply(d,p,key,s.setdefault('blocks',{}),old,held,fills,trace,entry,recover)
    if new is not None and (new!=old).any():
        for j in np.flatnonzero(p.pending):
            a=np.flatnonzero(p.orders[:,j]>0)[-1]
            assert a+d['entry_delay']+(a%9!=8)>=9*p.day
            p.log.append((j,p.day,a))
    return new


from rules298 import placed


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    if not p.log or not d['fresh'][i,j]:
        return None
    sale=np.flatnonzero(fills[:buy,j]<0)
    lo=sale[-1] if len(sale) else -1
    orders=[a for z,day,a in p.log if z==j and lo<a<buy]
    price=d['hour_o'][t,h,j].round(12)
    last=d['c'][i,j].round(12)
    if last>=price:
        return None
    if key=='C':
        if not orders and i>t and any(day==i and z!=j for z,day,a in p.log):
            return d['c'][t:i+1,j][d['fresh'][t:i+1,j]].max().round(12)
    elif i==t and orders:
        cp=d['hour_c'][:p.day].reshape(-1,17)[:,j].round(12)
        q=cp[placed(d,p,j,buy)]
        if key=='A':
            if price>cp[orders[0]]>last:
                return cp[orders[0]]
        elif price<cp[orders[-1]] and last<q:
            return q


def recover(d,p,key,j,sale,level):
    t=p.day-1
    c=d['c'][t,j].round(12)
    return d['fresh'][t,j] and (c>level or (key=='A' and c==level))
