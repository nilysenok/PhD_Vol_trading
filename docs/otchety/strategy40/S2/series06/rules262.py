"""One opportunity after liquidation, qualified from already known prices."""
import numpy as np
from book import price
from decimal import Decimal
from .rules261 import start,paused,detail as prior,checks,power,MATCH,PAIRS,GROUPS,FILES as OLD

FILES=(*OLD,'rules261.py')


def check(p,k,d,j,history):
    r=d+p.first
    if k in 'DT' or p.initial[r,j]:
        return 1.
    z=history[history['j']==j][-1]
    i=int(z['day'])+p.first
    assert p.initial[i,j] and r-i in (2,3)
    f=p.close[r,j,1]
    if k=='A':
        return float(f<p.close[i,j,1])
    if not z['q']:
        return 0.
    h,slot=divmod(int(z['sell']),54)
    assert h==1 and i+h<r
    if k=='B':
        return float(Decimal(str(f))<price(z['x'],-p.scenario.bp))
    low=p.low[i+h:r+1,j].reshape(-1)[slot:54*(r-i-h)+1]
    return float(np.isfinite(low).any() and f<np.nanmin(low))


def rules(p):
    n,stop,down=start(p)
    d=paused(n,stop,lambda i,j,r:down[r,j])
    p.extra_fields=[('effective','f8')]
    p.adjust=check
    return dict(A=d,B=d,C=d,D=d,T=n)


def detail(p,b,arr,cfg):
    extra=prior(p,b,arr,cfg)
    d=b['D']
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        for field in ('day','j','q','o','buy','net','sell','debit','credit'):
            assert np.array_equal(x[field][yes],d[field][yes])
        extra[k].update(rejected=(x['effective']==0).sum(),skipped=d['net'][~yes].sum()/100)
    return extra
