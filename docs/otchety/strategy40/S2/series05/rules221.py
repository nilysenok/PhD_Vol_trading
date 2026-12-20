"""One hour of known prices before the next order."""
from dataclasses import replace
import numpy as np
from .rules219 import GROUPS,PAIRS,MATCH,filtered,morning,compare,FILES as PRIOR

FILES=(*PRIOR,'rules219.py')


def masks(q):
    g=q[:,:,0]
    last=q[:,:,6]
    above=q[:,:,1:6].max(2)>g
    pause=(np.abs(q[:,:,1:4]-g[:,:,None])<=g[:,:,None]*.0025).all(2)
    return last<g,above&(last<q[:,:,:6].min(2)),pause&(last<.9975*g)


def rules(p):
    d=morning(p)
    q=p.close[:,:,:7]
    e=d.signal&np.isfinite(q).all(2)
    return filtered(replace(d,signal=e,accept=e,entry=7),masks(q))


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    for k in 'ABC':
        x=b[k]
        i,j=x['day']+p.first,x['j']
        outside=(x['q']>0)&~(p.close[i,j,1]<p.close[i,j,0])
        extra[k].update(outside=[(outside&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                        new=x['net'][outside].sum()/100)
    return extra


def checks(k,s):
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0)
