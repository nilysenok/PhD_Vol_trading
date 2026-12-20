"""Exclude own return from breadth. No ex-post crisis labels."""
from dataclasses import replace
import numpy as np
from k12dev import past
from series02.daily import lag
from .rules165 import rules as start,FILES as HISTORY,PAIRS,GROUPS
from .night import filtered,normal
FILES=(*HISTORY,'rules165.py')


def cooldown(n):
    ok=np.ones(len(n),bool)
    active=False
    for i,value in enumerate(n):
        if value==0:
            active=False
        if value>=2:
            ok[i]=not active
            active=True
    return ok


def rules(p):
    u=start(p)['B']
    n=u.signal.sum(1)
    w=np.full_like(u.shock,np.nan)
    for j in range(w.shape[1]):
        x=np.delete(u.shock,j,axis=1)
        m=np.isfinite(x).sum(1)>=12
        w[m,j]=np.nanmax(x[m],axis=1)-np.nanmin(x[m],axis=1)
    i,h=p.market[:,45,3],p.market[:,39,3]
    masks=[(n[:,None]==1)&(w<past(w,60,120)),((lag(i)>h)&(i>h))[:,None],cooldown(n)[:,None]]
    p.mass=n[p.first:]>=2
    return {k:replace(u,accept=u.signal&m) for k,m in zip('ABCD',masks+[True])}


def detail2(p,b,arr,cfg):
    extra=filtered(p,b,arr,cfg)
    for k in 'ABC':
        extra[k]['many']=[b[h]['net'][p.mass[b[h]['day']]].sum()/100 for h in (k,'D')]
    return extra


def checks(k,s):
    return dict(**normal(k,s),tail=all(s[sc]['arms'][k]['without_top3']>0 for sc in ['base','late']))
