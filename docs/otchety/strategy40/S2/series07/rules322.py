"""Only closed bar prices are proxies for turnover. No historical sale is assumed."""
from decimal import Decimal
import numpy as np
from series02.daily import lag
from book import charge,cents,price
from .filters import (filter_orders,detail as ordinary,fall,PAIRS,GROUPS,VARIABLE,MATCH,
                      common_checks,power,FILES as OLD)
FILES=(*OLD,'filters.py')


def levels(p):
    z=p.low[:,:,1:49]*p.volume[:,:,1:49]
    v=z.reshape(*z.shape[:2],16,3).sum(3)
    end=p.close[:,:,3:49:3]
    pos=np.argsort(-v,axis=2,kind='stable')
    rank=np.take_along_axis(end,pos,axis=2)
    full=p.present[:,:,1:49].all(2)
    last=p.close[:,:,50]
    raw=fall(p,49,51)&(last<lag(last))&full
    allow={k:np.zeros_like(raw) for k in 'ABC'}
    p.pricing={}
    for i,j in zip(*np.where(raw)):
        ids=np.flatnonzero(full[max(0,i-40):i,j])+max(0,i-40)
        if len(ids)<20:
            raw[i,j]=False
            continue
        def exact(x):
            return Decimal(str(x))
        a=list(map(exact,rank[i,j,:4]))
        m=sorted(map(exact,rank[ids[-20:],j,0]))
        ref=(a[0],sum(a)/4,(m[9]+m[10])/2)
        for k,r in zip('ABC',ref):
            p.pricing[k,i,j]=r
            allow[k][i,j]=exact(last[i,j])<r and (k!='B' or exact(end[i,j,-1])>=r)
    return raw,allow


def rules(p):
    return filter_orders(p,*levels(p))


def differences(p,k,x,cfg):
    total=np.zeros(2,np.int64)
    gone=np.zeros(2,int)
    for r in x[x['q']>0]:
        d,j=int(r['day']),r['j']
        q=int(r['q'])
        level=p.pricing[k,d+p.first,j]
        debit,fee=charge(q,price(r['o'],cfg.bp))
        assert debit==r['debit']
        diff=cents(q*level)-debit-fee
        total[int(d>=p.split)]+=diff
        gone[int(d>=p.split)]+=int(diff<=0)
    return dict(discount=total/100,vanished=gone)


def detail(p,b,arr,cfg):
    extra=ordinary(p,b,arr,cfg)
    for k in 'ABC':
        extra[k].update(differences(p,k,b[k],cfg))
    return extra


def checks(k,s):
    return dict(**common_checks(k,s),price=min(s['base']['extra'][k]['discount'])>0)
