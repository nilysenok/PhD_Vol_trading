"""Only closed bars can trigger an order to sell."""
from decimal import Decimal
import numpy as np
from book import charge,price
from .rules311 import enter,pairs,details,PAIRS,VARIABLE,checks as longer,power as ready,FILES as OLD
from .orders import coverage
FILES=(*OLD,'rules311.py')
GROUPS=[tuple('ABCDUV')]


def execute(p,key,i,j,o,q,paid,cfg,limit):
    if key=='V':
        return 56
    if key in 'DU':
        return limit
    for night in range(1,4):
        t=i+night
        for k in (1,45):
            c=p.close[t,j,k]
            if not np.isfinite(c):
                continue
            if key=='A':
                hit=c>=p.open[i,j,p.h[i,j]-3]
            elif key=='B':
                e=p.close[i-1,j,45]
                m,r=p.market[t,k,3],p.market[i-1,45,3]
                d=lambda a:Decimal(str(a))
                hit=np.isfinite(e+m+r) and d(c)*d(r)>=d(m)*d(e)
            else:
                value,fee=charge(q,price(c,-cfg.bp))
                hit=value-fee>=paid
            if hit:
                return night*54+k+1
    return limit


def rules(p):
    return enter(p,execute,'ABCDUV')


def difference(p,x,y):
    right=p.first+x['day']
    left=p.market[right,x['buy'],0]
    def estimate(a):
        return p.market[right+a['sell']//54,a['sell']%54,0]
    m=(x['q']>0)
    value=np.full(len(x),np.nan)
    value[m]=((x['net']-y['net'])[m]-x['debit'][m]*(estimate(x)[m]-estimate(y)[m])/left[m])/100
    groups=x['day']<p.split,x['day']>=p.split
    return dict(**pairs(p,x,y),paired=[np.isfinite(value[t]).sum() for t in groups],
                equal=[np.nansum(value[t]) for t in groups])


def event_counts(x,u):
    picked=x['sell']!=u['sell']
    pnl=x['net']-u['net']
    partition=[picked&(x['sell']//54==t) for t in range(1,4)]
    assert sum(pnl[m].sum() for m in partition)==pnl.sum()
    return dict(early_loss=(picked&(x['net']<0)).sum(),by_night=[pnl[m].sum()/100 for m in partition],
                missed=(picked&(x['sell']>x['due'])).sum())


def detail(p,b,arr,cfg):
    extra=details(p,b)
    for k in 'ABC':
        extra[k].update(**event_counts(b[k],b['U']),short=difference(p,b[k],b['V']))
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]['short']
    return dict(**longer(k,s),other=min(z['equal'])>0,
                money=min(np.subtract(t['arms'][k]['halves'],t['arms']['V']['halves']))>0)


def power(k,s):
    z=s['extra'][k]['short']
    return ready(k,s) and coverage(s,'V') and min(z['changes'])>=10 and min(z['paired'])>=20
