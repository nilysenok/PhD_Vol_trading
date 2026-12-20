"""One morning quantity with earlier exits, no recycling the original reserve."""
from dataclasses import replace
import numpy as np
from .rules218 import morning,FILES as PRIOR
from series04.longbook import GROUPS,PAIRS

FILES=(*PRIOR,'rules218.py')


def full(p):
    n=morning(p)
    e=n.signal&(p.close[:,:,1]<p.close[:,:,0])
    return replace(n,signal=e,accept=e)


def first(p,key,i,j,opening,q,cfg):
    return key=='A' or (key=='C' and p.close[i,j,50]>=p.close[i,j,0])


def due(p,k,i,j,o,q,cost,cfg,limit):
    if k=='C' and not p.close[i,j,50]>=p.close[i,j,0]:
        for h in range(1,4):
            if p.close[i+h,j,45]>=p.close[i,j,0]:
                return 54*h+46
    return limit


def rules(p):
    d=full(p)
    p.early=first
    p.execute=due
    p.fallback=True
    return dict(A=d,B=replace(d,anchor=np.full_like(d.anchor,62)),C=d,D=d)


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k,x in b.items():
        for field in ('day','j','buy','q','o','debit'):
            assert np.array_equal(x[field],d[field])
        yes=(x['q']>0)&(x['sell']!=d['sell'])
        same=x['sell']==d['sell']
        assert np.array_equal(x['net'][same],d['net'][same])
        flows=[(x['net']-x['next_net']).sum(),*x['future_net'].sum(0)[:4]]
        assert sum(flows)==x['net'].sum()
        extra[k]=dict(flows=np.array(flows)/100,changes=[(yes&m).sum() for m in
                      (x['day']<p.split,x['day']>=p.split)],fail=x['early_miss'].sum())
    return extra


def checks(k,s):
    t=s['base']
    def after(h):
        return t['arms'][h]['net']-t['extra'][h]['interest']
    return dict(cash=after(k)>after('D'))


def power(k,s):
    return min(s['extra'][k]['changes'])>=10
