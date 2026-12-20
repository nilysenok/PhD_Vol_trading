"""One additional observed bar, including its opportunity cost."""
from dataclasses import replace
import numpy as np
from .rules218 import change
from .rules219 import filtered,morning,compare,MATCH,PAIRS,FILES as PRIOR
from series04.rules211 import common

FILES=(*PRIOR,'rules219.py','../series04/rules211.py','../series04/rules184.py','../series04/rules182.py')
GROUPS=[tuple('ABCDU')]


def masks(c,l,h,v,m):
    turnover=l*v
    width=np.log(h/l)
    falls=c[:,:,1]<c[:,:,0]
    a=falls&(turnover[:,:,1]<turnover[:,:,0])&(width[:,:,1]<width[:,:,0])
    support=l[:,:,1]>=l[:,:,0]
    b=support&(turnover[:,:,1]>turnover[:,:,0])
    d=falls&support&(h[:,:,1]<=h[:,:,0])&(m[:,1,None]>m[:,0,None])
    return a,b,d


def rules(p):
    n=morning(p)
    e=n.signal&(p.close[:,:,1]<p.close[:,:,0])
    u=replace(n,signal=e,accept=e)
    bars=[v[:,:,1:3] for v in (p.close,p.low,p.high,p.volume)]
    return dict(**filtered(replace(u,entry=3),masks(*bars,p.market[:,1:3,3])),U=u)


def relative(p,x,y,cfg):
    paired=common(p,x,y)
    cost=change(x,y,cfg)
    assert round((cost['cost']+cost['amount']+cost['other'])*100)==x['net'].sum()-y['net'].sum()
    return dict(early=paired['equal'],matches=paired['paired'],**cost)


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    for k in 'ABCD':
        extra.setdefault(k,{}).update(relative(p,b[k],b['U'],cfg))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,early=min(t['early'])>0)


def power(k,s):
    return min(s['extra'][k]['matches'])>=20
