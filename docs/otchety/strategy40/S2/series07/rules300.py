"""Today's partial move tested against a distribution ending yesterday."""
import numpy as np
from k12dev import past
from series02.daily import lag
from .orders import source,install,parts,compare,coverage,PAIRS,FILES,VARIABLE

GROUPS=[tuple('ABCDTU')]


def levels(p,h):
    p0=lag(p.close[:,:,45])
    daily=np.log(p.close[:,:,45]/p0)
    first=np.take_along_axis(p.close,(h-1)[:,:,None],2)[:,:,0]
    x=np.log(first/p0)
    m,s=past(daily,60,120),past(daily,60,120,True)
    return np.isfinite(m+s+x),(x<0)&(s>0)&(x<m-2*s)


def decide(p,h):
    valid,hit=levels(p,h)
    times=dict(A=np.where(hit,46,h),B=np.where(hit,h,46),C=np.where(hit,51,h),D=h,T=h,U=46)
    allowed=dict(A=valid,B=valid,C=valid&(~hit|(p.close[:,:,50]>=p.close[:,:,45])))
    return times,allowed,hit


def rules(p):
    src,h=source(p)
    times,allowed,p.hit=decide(p,h)
    return install(p,src,times,allowed)


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg)
    ref=b['U']
    for k,x in b.items():
        hit=p.hit[x['day']+p.first,x['j']]
        active=x['q']>0
        extra[k].update(deep=[(hit&active&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                        deep_net=x['net'][hit].sum()/100)
        if k in 'ABC':
            v=compare(p,x,ref,cfg)
            different=(active&(ref['q']>0)&(x['buy']!=ref['buy']))|(active!=(ref['q']>0))
            extra[k].update(evening=v,changes=[(m&different).sum() for m in (x['day']<p.split,x['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']
    return dict(evening=min(t['extra'][k]['evening']['scaled'])>0,
                net=min(np.subtract(t['arms'][k]['halves'],t['arms']['U']['halves']))>0)


def power(k,s):
    return coverage(s,'DTU') and min(s['extra'][k]['changes'])>=10
