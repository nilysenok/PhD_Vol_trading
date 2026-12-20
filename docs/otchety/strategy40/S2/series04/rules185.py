"""First full hour plus one observed bar, equal delay for the comparator."""
from dataclasses import replace
import numpy as np
from k12dev import past
from .longbook import order,PAIRS,GROUPS
from .rules180 import scale,normalized
from .rules181 import major,lag
from .rules184 import source,FILES as PRIOR

FILES=(*PRIOR,'rules184.py')
MATCH=False


def morning(p):
    k=slice(1,8)
    l=p.low[:,:,k]
    turn=(l*p.volume[:,:,k]).sum(2)
    span=(p.high[:,:,k].max(2)-l.min(2))/p.open[:,:,1]
    y=np.where(p.present[:,:,k].all(2),p.close[:,:,7]/p.open[:,:,1]-1,np.nan)
    return turn>=past(turn,20,40),major(y)&(y<=0),span<past(span,20,40)


def rules(p):
    z,s,u=source(p)
    e=lag(u)==1
    d=replace(order(p,lag(z),lag(s),e,224,8),reference=p.close[:,:,7])
    return {k:replace(d,accept=e&a) for k,a in zip('ABCD',(*morning(p),e))}


def detail(p,b,arr,cfg):
    extra={}
    y=b['D']
    for k in 'ABC':
        x=b[k]
        m=x['q']>0
        assert np.array_equal(x[m],y[m])
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,y)),omitted=y['net'][~m].sum()/100)
    return extra


def checks(k,s):
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0)
