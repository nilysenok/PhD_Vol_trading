"""One morning observation after a previous holding. No entry at that observation."""
import numpy as np
from .milestone import GROUPS,PAIRS,VARIABLE,FILES as COMMON,setup,checks,power
from .rules392 import detail as summary

FILES=(*COMMON,'rules392.py')


def event(p,k,i,j,b,o,q,cfg,r):
    close=p.close[i,j,50]
    yes=close<r['center'] and (k=='A' or k=='B' and close>=r['floor'])
    return 50 if yes else -1


def deadline(p,k,i,j,b,t,cfg):
    return 0 if k in 'CT' or t==50 else 51


def execute(p,k,i,j,o,q,cost,cfg,limit):
    x=p.current
    if k=='A' and x['trigger']==50:
        return 56
    if k=='C':
        g,f=p.close[i+1,j,:2]
        if np.isfinite(g+f):
            x['morning']=int(f<g)
        if x['morning']==1:
            return 61+cfg.delay
        return 56
    return limit


def rules(p):
    r=setup(p,event,fallback=deadline)
    p.extra_fields.append(('morning','i2'))
    init=p.prepare
    def prepare(p,k,a,cfg,prior):
        init(p,k,a,cfg,prior)
        a['morning']=-1
    p.prepare,p.execute=prepare,execute
    return r


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg)
    x=b['C']
    gap=x['net']-b['T']['net']
    z['C']['state']=[[(m.sum(),x['net'][m].sum()/100,gap[m].sum()/100)
                      for m in ((x['q']>0)&part&(x['morning']==h) for h in (-1,0,1))]
                     for part in (x['day']<p.split,x['day']>=p.split)]
    return z
