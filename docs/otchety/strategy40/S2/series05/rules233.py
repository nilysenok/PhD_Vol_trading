"""Only closed snapshots. Auction and overnight moves cannot be earned."""
import numpy as np
from k12dev import past
from .rules232 import cohort,lag,events,GROUPS,PAIRS,MATCH,scale,normalized,FILES as PRIOR

FILES=(*PRIOR,'rules232.py')


def paths(r):
    hourly=r[:,:,:7]
    n=hourly.argmin(2)
    a=(n>=2)&(n<=4)&(hourly.min(2)<r[:,:,-1])
    return a,(hourly<0).all(2),(hourly[:,:,:2]>0).all(2)


def rules(p):
    slots=[6,12,18,24,30,36,42,45]
    y=p.close[:,:,slots]
    m=p.market[:,slots,3][:,None,:]
    r=np.log(y/lag(y[:,:,-1:]))-np.log(m/lag(m[:,:,-1:]))
    v,s,_=events(p)[1]
    raw=np.isfinite(r).all(2)&(v<0)&(s>0)&(v<past(v,60,120)-s)&(y[:,:,-1]<lag(y[:,:,-1]))
    p.back=p.close[:,:,0]>=lag(y[:,:,-1],2)
    p.down=(p.close[:,:,1]/lag(y[:,:,-1],2))<(p.market[:,1,3,None]/lag(m[:,:,-1],2))
    return cohort(p,raw,paths(r))


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k,x in b.items():
        r=x[x['q']>0]
        i,j=r['day']+p.first,r['j']
        back=p.back[i,j]
        held=p.down[i,j]&np.isfinite(p.market[i,r['buy'],0]+p.market[i+r['sell']//54,r['sell']%54,0])
        groups=[held&m for m in (r['day']<p.split,r['day']>=p.split)]
        same=x['q']>0
        assert np.array_equal(x[same],d[same])
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),retained=[u.sum() for u in groups],
                      down=[r['net'][u].sum()/100 for u in groups],auction=back.sum(),
                      restored=r['net'][back].sum()/100,omitted=d['net'][~same].sum()/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,discount=min(t['down'])>0)


def power(k,s):
    return min(s['extra'][k]['retained'])>=20
