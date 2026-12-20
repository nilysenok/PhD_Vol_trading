"""Completed bars only. Volume eligibility cannot use the future execution."""
import numpy as np
from k12dev import past
from .rules261 import (start,paused,detail as history,checks as required,power as enough,
                       MATCH,PAIRS,GROUPS,FILES as OLD)

FILES=(*OLD,'rules261.py')


def resources(p):
    flows=p.low*p.volume
    v=flows[:,:,1]
    cash=flows[:,:,9:46].sum(2)
    v=np.where(v>0,v,np.nan)
    cash=np.where(cash>0,cash,np.nan)
    return (v/past(v,60,120),np.log(p.close[:,:,0]/p.close[:,:,1])/v,
            cash>=past(cash,60,120))


def rules(p):
    n,stop,down=start(p)
    v,m,q=resources(p)
    conditions=[lambda i,j,r:v[r,j]>1 and v[r,j]>v[i,j],lambda i,j,r:m[r,j]<m[i,j],
                lambda i,j,r:q[r-1,j],lambda i,j,r:True]
    out={'T':n}
    for k,ok in zip('ABCD',conditions):
        out[k]=paused(n,stop,lambda i,j,r:down[r,j] and ok(i,j,r))
    return out


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    for k,t in extra.items():
        v=b[k]
        yes=(v['q']>0)&~p.initial[v['day']+p.first,v['j']]
        ok=yes&~(v['over_in']|v['over_out'])
        t.update(unconstrained=ok.sum(),clean=[v['net'][ok&mask].sum()/100
                                             for mask in (v['day']<p.split,v['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    big=s['m50']['arms']
    return dict(**required(k,s),clean=min(t['clean'])>0,large=big[k]['net']>big['D']['net'])


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['again'])>=10
