"""Size before the first protected evening attempt, without observing the outcome."""
from decimal import Decimal
import numpy as np
from k12dev import cap
from book import price
from .late import fall,create,VARIABLE,FILES,coverage
from .orders import submit as protected,compare

GROUPS=[tuple('ABCU')]
PAIRS=[(k,'U',0.) for k in 'ABC']


def submit(p,key,i,j,k,budget,lot,cfg,row):
    if key!='A':
        return protected(p,key,i,j,k,budget,lot,cfg,row)
    hi=max(p.high[i,j,43:46])
    q=int(budget//(lot*price(hi,cfg.bp)))*lot
    row['posted'],row['guard']=q,hi
    if not q:
        row['status']='sub_lot'
    elif not p.present[i,j,k]:
        row['status']='no_open'
    elif p.open[i,j,k]>hi:
        row['status']='guard'
    else:
        o=p.open[i,j,k]
        return o,price(o,cfg.bp),q


def prepare(p,key,row,cfg,earlier):
    row['effective']=1.
    if key!='B':
        return
    i,j=p.first+row['day'],row['j']
    k=46+cfg.delay
    if i<60:
        return
    n=0
    for t in range(i-60,i):
        e=p.close[t,j,45]
        if np.isfinite(e) and (not p.present[t,j,k] or
            Decimal(str(p.open[t,j,k]))>Decimal(str(e))*Decimal('1.005')):
            n+=1
    row['warnings']=n
    if n>=2:
        row['effective']=.5


def assign(p,m):
    r=create(p,dict.fromkeys('ABCU',m))
    p.ceiling=lambda p,k,i,j,cfg,v:np.minimum(v,cap(p,8,cfg.upper)[i,j]) if k=='C' else v
    p.extra_fields.extend([('effective','f8'),('warnings','i2')])
    p.adjust,p.prepare,p.submit=True,prepare,submit
    return r


def rules(p):
    return assign(p,fall(p,43,46))


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['U']
        changes=x['q']!=y['q']
        extra[k]=dict(**compare(p,x,y,cfg),warnings=(x['effective']==.5).sum(),
                    changes=[(changes&m).sum() for m in (x['day']<p.split,x['day']>=p.split)])
        assert not any(extra[k]['quote'])
    return extra


def checks(k,s):
    t=s['base']
    x,y=t['arms'][k],t['arms']['U']
    def overload(h,l):
        a=s[h]['arms'][l]
        return a['over_buy']+a['over_sell']
    return dict(scaled=min(t['extra'][k]['scaled'])>0,
                pressure=all(overload(h,k)<overload(h,'U') for h in ('base','m50','m100')),
                risk=x['drawdown_pct']<y['drawdown_pct'] and x['annual_pct']>=y['annual_pct'])


def power(k,s):
    return coverage(s,'U') and min(s['extra'][k]['changes'])>=10
