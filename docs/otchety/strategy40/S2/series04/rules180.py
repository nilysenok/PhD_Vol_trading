"""Ordinary fixed exposure independent of current returns."""
import numpy as np
from dataclasses import replace
from k12dev import past
from series03.night import events
from .longbook import order,PAIRS,GROUPS

MATCH=False


def dates(p):
    t,j=np.indices(p.close.shape[:2])
    return ((t+j-p.first)%6==0)&(t>=p.first)&(t+5<len(t))


def rules(p):
    x,s,e=events(p)[0]
    m=past(x,60,120)
    schedule=dates(p)&np.isfinite(x+m)&(s>0)
    d=order(p,x,s,schedule,278)
    return {k:replace(d,accept=schedule&a) for k,a in
            zip('ABCD',[e,(x>0)&(x>m+2*s),abs(x-m)<=.5*s,schedule])}


def scale(p,x):
    r=x[x['q']>0]
    i,j=r['day']+p.first,r['j']
    move=p.market[i+r['sell']//54,r['sell']%54,0]/p.market[i,r['buy'],0]-1
    v=move*r['debit']
    mask=[np.isfinite(move)&a for a in (r['day']<p.split,r['day']>=p.split)]
    return np.array([[(r['net']-v)[m].sum()/100,r['debit'][m].sum()/100] for m in mask])


def normalized(a,d):
    x,y=a[:,1],d[:,1]
    return np.minimum(x,y)*(a[:,0]/x.clip(min=1)-d[:,0]/y.clip(min=1))


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        m=x['q']>0
        assert np.array_equal(x[m],y[m])
        a=scale(p,x)
        extra[k]=dict(comparison={h:normalized(a,scale(p,b[h])) for h in 'ABCD'},
                      omitted=y['net'][~m].sum()/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]['comparison']
    return dict(direction=k=='A',ordinary=min(t['D'])>0,
                opposite=k!='A' or (min(t['B'])>0 and min(t['C'])>0))
