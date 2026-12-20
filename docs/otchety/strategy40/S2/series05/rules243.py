"""Only earlier slots with a final close contribute to participation estimates."""
import numpy as np
from dataclasses import replace
from k12dev import cap
from .rules219 import morning,scale,normalized,PAIRS,GROUPS,MATCH,FILES as PRIOR

FILES=(*PRIOR,'rules219.py')


def restrict(key,r,normal):
    if len(r)<20:
        return np.nan
    last=r[-20:]
    if key=='C':
        return min(normal,last[-5:].min())
    levels=np.median(last.reshape(4,5),axis=1)
    return min(normal,levels[-1]) if (np.diff(levels)<0).all() else normal


def limit(p,key,i,j,cfg,normal):
    if key=='D':
        return normal
    if key=='A':
        return np.minimum(normal,cap(p,46,cfg.upper)[i,j])
    h=8 if key=='B' else 2+cfg.delay
    a=slice(i-40,i)
    price=(p.high if cfg.upper else p.low)[a,j,h]
    valid=p.present[a,j,h]&p.present[a,j,53]
    return restrict(key,(price*p.volume[a,j,h])[valid],normal)


def rules(p):
    n=morning(p)
    e=n.signal&(p.close[:,:,1]<p.close[:,:,0])
    p.ceiling=limit
    return dict.fromkeys('ABCD',replace(n,signal=e,accept=e))


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k,x in b.items():
        yes=x['q']>0
        assert np.array_equal(x['o'][yes],d['o'][yes]) and np.array_equal(x['x'][yes],d['x'][yes])
        clear=yes&~x['over_in']&~x['over_out']
        m=x['q']!=d['q']
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),
                      quantity=[(m&h).sum() for h in (x['day']<p.split,x['day']>=p.split)],
                      smaller=(x['q']<d['q']).sum(),clean=x['net'][clear].sum()/100,normal=clear.sum())
    return extra


def checks(k,s):
    t=s['base']
    def pressure(k):
        a=t['arms'][k]
        return a['over_buy']+a['over_sell']
    return dict(scaled=min(t['extra'][k]['comparison'])>0,pressure=pressure(k)<pressure('D'))


def power(k,s):
    return min(s['extra'][k]['quantity'])>=10
