"""Path of the five-session loss, based only on observed evening closes."""
from dataclasses import replace
import numpy as np
from k12dev import past
from .longbook import block,order,PAIRS,GROUPS
from .rules180 import scale,normalized
from .rules181 import week,lag

FILES=('rules180.py','rules181.py')
MATCH=False


def path(y):
    w=np.stack([lag(y,t) for t in (5,4,3,2,1)]+[y])
    losses=np.maximum(0,-np.log(w[1:]/w[:-1]))
    trough=w[1:4].min(axis=0)
    return (3*losses.max(0)>=2*losses.sum(0),(losses>0).sum(0)>=4,
            (w[4]>trough)&(w[4]<w[0])&(y<trough),np.isfinite(w).all(0))


def filtered(p,z,s,e,masks,deep):
    p.deep=deep
    d=order(p,z,s,e,278)
    return {k:replace(d,accept=e&a) for k,a in zip('ABCD',(*masks,e))}


def rules(p):
    z,s,u=week(p)[0]
    a,b,c,m=path(p.close[:,:,45])
    return filtered(p,z,s,block(p,u&m,5),(a,b,c),z<past(z,60,120)-3*s)


def bands(p,x):
    r=x[x['q']>0]
    i,j=r['day']+p.first,r['j']
    is_deep=p.deep[i,j]
    sets=[r[~is_deep],r[is_deep]]
    money=np.stack([scale(p,a) for a in sets])
    counts=[]
    for a in sets:
        d=a['day']+p.first
        seen=np.isfinite(p.market[d,a['buy'],0]+p.market[d+a['sell']//54,a['sell']%54,0])
        counts.extend([(seen&(a['day']<p.split)).sum(),(seen&(a['day']>=p.split)).sum()])
    return money,counts


def detail(p,b,arr,cfg):
    extra={}
    y=b['D']
    control,_=bands(p,y)
    for k in 'ABC':
        x=b[k]
        m=x['q']>0
        assert np.array_equal(x[m],y[m])
        a,count=bands(p,x)
        delta=a[:,:,0]-control[:,:,0]*a[:,:,1]/control[:,:,1].clip(min=1)
        extra[k]=dict(comparison=normalized(a.sum(0),control.sum(0)),layers=count,
                      adjusted=delta.sum(0),omitted=y['net'][~m].sum()/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,depth=min(t['adjusted'])>0)


def power(k,s):
    return min(s['extra'][k]['layers'])>=5
