"""Only earlier executed buys, marked at today's first continuous close."""
from decimal import Decimal
import numpy as np
from book import cents,charge,price
from .rules245 import GROUPS,PAIRS,full,FILES as PRIOR
from .rules232 import SETS,SECTOR,scale,normalized,FILES as MORE

FILES=(*PRIOR,*MORE,'rules245.py','rules232.py')
MATCH=False


def mark(p,d,r):
    j,i=r['j'],d+p.first
    last=p.close[i,j,1]
    if not np.isfinite(last):
        last=p.close[i-1,j,p.present[i-1,j]][-1]
    q=int(r['q'])
    buy=sum(charge(q,price(r['o'],p.scenario.bp)))
    return cents(Decimal(str(last))*q)-buy


def weight(p,k,d,j,history):
    if k=='D':
        return 1.
    fills=history[history['q']>0]
    if k=='C':
        closed=fills[(fills['j']==j)&(fills['day']>=d-24)&(fills['day']<d-4)]
        return 0. if len(closed) and closed[-1]['net']<0 else 1.
    active=fills[fills['day']>=d-4]
    if k=='A':
        sector=SECTOR[j]
        return .5 if sector>=0 and any(mark(p,d,r)<0 for r in active if SECTOR[r['j']]==sector) else 1.
    for day in np.unique(active['day']):
        group=active[active['day']==day]
        if len(group)>=2 and sum(mark(p,d,r) for r in group)<0:
            return 0.
    return 1.


def rules(p):
    p.extra_fields=[('effective','f8')]
    p.adjust=weight
    return dict.fromkeys('ABCD',full(p))


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        assert np.all(x['q']<=d['q']) and np.all(x['sell'][yes]//54==4)
        same=x['q']==d['q']
        assert np.array_equal(x['net'][same],d['net'][same])
        v=(arr[k]['net']-arr['D']['net']).sum(1)
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),
                      reduced=[(~same&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                      skipped=d['net'][~yes].sum()/100,amount=(x['net']-d['net'])[yes].sum()/100,
                      trimmed=(v.sum()-np.sort(v)[-3:].sum())/100)
    return extra


def checks(k,s):
    t=s['base']
    a=t['extra'][k]
    return dict(scaled=min(a['comparison'])>0,trim=a['trimmed']>0,
                risk=t['arms'][k]['portfolio_dd_pct']<t['arms']['D']['portfolio_dd_pct'])


def power(k,s):
    return min(s['extra'][k]['reduced'])>=10
