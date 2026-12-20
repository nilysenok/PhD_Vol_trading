"""Second budget known before its opening, independent of the second price."""
from decimal import Decimal
import numpy as np
from book import charge,price
from .rules261 import (start,paused,detail as history,checks,power as enough,
                       MATCH,PAIRS,GROUPS,FILES as OLD)

FILES=(*OLD,'rules261.py','at_open.py')
VARIABLE=True


def prepare(p,k,r,cfg,history):
    i,j=int(r['day']),int(r['j'])
    if k in 'DT' or p.initial[i+p.first,j]:
        return
    order,=history[(history['j']==j)&(history['day']>=i-3)]
    q=int(order['q'])
    if not q:
        return
    assert order['day']+order['sell']//54<i
    if k=='C':
        r['bound_q']=q
    if k=='A':
        debit,fee=charge(q,price(order['o'],cfg.bp))
        r['bound_cash']=debit+fee
    if k=='B':
        credit,fee=charge(q,price(order['x'],-cfg.bp))
        r['bound_cash']=credit-fee


def submit(p,k,i,j,t,budget,lot,cfg,row):
    again=not p.initial[i,j]
    if again and not (row['bound_cash'] or row['bound_q']):
        row['status']='filter'
        return None
    if again and k in 'AB':
        limit=Decimal(max(0,int(row['bound_cash'])-2))/Decimal('100.05')
        budget=min(budget,limit)
    if not p.present[i,j,t]:
        row['status']='no_open'
        return None
    opening=p.open[i,j,t]
    paid=price(opening,cfg.bp)
    qty=int(budget//(paid*lot))*lot
    if again and k=='C':
        qty=min(qty,int(row['bound_q'])//lot*lot)
    if again and k in 'AB':
        assert sum(charge(qty,paid))<=row['bound_cash']
    return opening,paid,qty


def rules(p):
    n,stop,down=start(p)
    d=paused(n,stop,lambda i,j,r:down[r,j])
    p.entries=dict.fromkeys('ABCDT',np.full(n.signal.shape,2))
    p.extra_fields=[('bound_q','i8'),('bound_cash','i8')]
    p.market_only=True
    p.prepare,p.submit=prepare,submit
    return dict(A=d,B=d,C=d,D=d,T=n)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    d=b['D']
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        assert np.all(x['q']<=d['q']) and np.array_equal(x['day'],d['day'])
        assert not (x['route'][yes]!='market').any()
        for f in ('o','x','buy','sell'):
            assert np.array_equal(x[f][yes],d[f][yes])
        less=x['q']<d['q']
        extra[k].update(reduced=[(less&v).sum() for v in (x['day']<p.split,x['day']>=p.split)],
                        cancelled=(less&~yes).sum(),released=(d['debit']-x['debit']).sum()/100)
    return extra


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['reduced'])>=10
