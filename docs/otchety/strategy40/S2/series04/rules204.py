"""Use previous executions known by 17:20. Do not rank today's same-bar fills."""
from dataclasses import replace
import numpy as np
from .longbook import block,order,GROUPS,PAIRS
from .rules180 import scale,normalized
from .rules181 import week
from .rules187 import SECTOR,FILES as PRIOR

FILES=(*PRIOR,'rules187.py')
MATCH=False


def active(history,d):
    earlier=history[(history['day']<d)&(history['q']>0)]
    return earlier[earlier['day']*54+earlier['sell']>54*d+45]


def adjust(p,k,d,j,history):
    if k=='D':
        return 1.
    if k=='A':
        return float(p.rare[d,j])
    open_rows=active(history,d)
    if k=='B':
        return .5 if SECTOR[j]>=0 and (SECTOR[open_rows['j']]==SECTOR[j]).any() else 1.
    return float(not p.mass[open_rows['day']].any())


def rules(p):
    z,s,u=week(p)[0]
    e=block(p,u,5)
    p.mass=e[p.first:].sum(1)>=3
    a=e.copy()
    for i in np.flatnonzero(p.mass)+p.first:
        j=np.flatnonzero(e[i])
        order_id=np.argsort(u[i-120:i,j].sum(0),kind='stable')
        a[i,j[order_id[2:]]]=False
    p.rare=a[p.first:]
    p.adjust=adjust
    p.extra_fields=[('effective','f8')]
    d=order(p,z,s,e,278)
    return {k:replace(d) for k in 'ABCD'}


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABC':
        x=b[k]
        retained=x['q']>0
        assert np.all(x['q']<=d['q'])
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),
                      reduced=(x['effective']==.5).sum(),skipped=(x['effective']==0).sum(),
                      omitted=d['net'][~retained].sum()/100,
                      amount=(x['net']-d['net'])[retained].sum()/100)
    return extra


def checks(k,s):
    t=s['base']
    return dict(scaled=min(t['extra'][k]['comparison'])>0,
                risk=t['arms'][k]['portfolio_dd_pct']<t['arms']['D']['portfolio_dd_pct'])
