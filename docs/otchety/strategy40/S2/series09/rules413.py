"""Early standing mandate M, followed by a first loss of yesterday's closing range."""
import numpy as np
from .join import (FILES,VARIABLE,MATCH,coverage,morning,calendar,schedule,create,describe,
                   accept,block,choose,departure,timing)

KEYS='ABCTUVW'
GROUPS=[(k,) for k in KEYS]
PAIRS=list(zip('ABC','TAA',[0.]*3))
REFS=dict(A='TUW',B='AVUW',C='ATUW')


def combine(p,m,r,h,loss):
    use=block(p,m.signal|(h>0),4)
    first=np.where(use,np.where(m.signal,1,2),0)
    delay=np.where(first==2,3,first)
    ix=dict(A=first,B=delay,C=first,T=first,U=block(p,m.signal,4).astype(int),
            V=delay,W=2*block(p,h>0,4))
    due={k:np.where((z==1)&(m.anchor==224)&(k not in 'TV')&~((k=='C')&loss),224,62)
         for k,z in ix.items()}
    p.combined=(first==1)&(h>0)
    return create(p,{1:(m,2),2:(r,h),3:(r,h+1)},ix,due)


def rules(p):
    m=morning(p)
    hours=calendar(p)['T']
    from dataclasses import replace
    y=replace(m)
    loss=np.roll(choose(p,dict(T=departure))['T']>0,1,0)
    # Use the range for every possible appointment before joint reservation.
    from .rules403 import prior
    low,mid,high=prior(p)
    y.reference,y.scale=mid,high-low
    y.shock=np.take_along_axis(p.close,(hours-1)[:,:,None],axis=2)[:,:,0]-mid
    return combine(p,m,y,hours,loss)


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg,PAIRS,REFS)
    for k,d,_ in PAIRS:
        x,y=b[k],b[d]
        for field in ('day','j','release'):
            assert np.array_equal(x[field],y[field])
        changed=(x['q']>0)&(y['q']>0)&(x['buy']!=y['buy'] if k=='B' else x['sell']!=y['sell'])
        both=p.combined[p.first+x['day'],x['j']]&(x['q']>0)
        extra[k].update(direct=[(changed&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                        simultaneous=[both.sum(),x['net'][both].sum()/100])
    extra['B']['timing']=timing(p,b['B'],b['A'],cfg)
    return extra


def checks(k,s):
    return accept(k,s,REFS,'U')


def power(k,s):
    t=s['extra'][k]
    return coverage(s,KEYS) and min(t['paired'])>=20 and min(t['direct'])>=10
