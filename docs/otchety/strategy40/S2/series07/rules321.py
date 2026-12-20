"""One irrevocable priority at the end of the last closed pair of bars."""
import numpy as np
from k12dev import NAMES,past
from rules81 import SECTORS
from series04.longbook import block
from .filters import filter_orders,detail as ordinary,PAIRS,GROUPS,VARIABLE,MATCH,common_checks,power
from .rules320 import FILES as OLD
FILES=(*OLD,'rules320.py')
SETS=[sorted(NAMES.index(h) for h in g.split()) for g in SECTORS]


def counts(z,good):
    m,s=[past(z,60,120,mad) for mad in (False,True)]
    visible=good&np.isfinite(z+m)&(s>0)
    full=visible.all(1)
    event=full[:,None]&(z<0)&(z<m-3*s)
    n=event.sum(1)
    normal=past(np.where(full,n,np.nan)[:,None],60,120)[:,0]
    return event,n,normal


def select(p,event,n,normal,z):
    agenda=block(p,event,4)
    a=agenda&np.isfinite(normal)[:,None]&((n<=normal)[:,None]|(agenda.cumsum(1)==1))
    w=np.log(p.close[:,:,48]/p.open[:,:,46])
    w[~p.present[:,:,46:49].all(2)]=np.nan
    now=np.stack([z[:,g].mean(1) for g in SETS],axis=1)
    then=np.stack([w[:,g].mean(1) for g in SETS],axis=1)
    b=np.zeros_like(event)
    for t,g in enumerate(SETS):
        other=np.arange(4)!=t
        switch=(now[:,t]<0)&(now[:,other].mean(1)>0)&(then[:,other].mean(1)<0)
        b[:,g]=agenda[:,g]&(agenda[:,g].cumsum(1)==1)&switch[:,None]
    return dict(A=a,B=b,C=agenda&(n==1)[:,None]&((z>0).sum(1)>=9)[:,None])


def rules(p):
    z=np.log(p.close[:,:,50]/p.open[:,:,49])
    good=p.present[:,:,49:51].all(2)
    z[~good]=np.nan
    event,n,normal=counts(z,good)
    return filter_orders(p,event,select(p,event,n,normal,z))


def detail(p,b,arr,cfg):
    extra=ordinary(p,b,arr,cfg)
    for k in 'ABCU':
        x=b[k]
        yes=x['q']>0
        d,n=np.unique(x['day'][yes],return_counts=True)
        parallel=yes&np.isin(x['day'],d[n>1])
        extra[k].update(several=(n>1).sum(),many=parallel.sum(),together=x['net'][parallel].sum()/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**common_checks(k,s),concentration=min(t['cut']+t['delta_cut'])>0)
