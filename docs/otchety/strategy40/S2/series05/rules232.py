"""One common first lag, then post-reservation subgroups."""
from dataclasses import replace
import numpy as np
from .rules227 import GROUPS,PAIRS,MATCH,SETS,SECTOR,scale,normalized,FILES as PRIOR
from .rules230 import starts,morning,block,lag,strongest,events

FILES=(*PRIOR,'rules227.py','rules230.py','../series04/verify_path.py')


def cohort(p,raw,masks,rise=None):
    if rise is None:
        rise=strongest(p.close[:,:,45])
    used=block(p,starts(p,raw)&rise,5)
    e=(lag(used)==1)&(p.close[:,:,1]<p.close[:,:,0])
    d=replace(morning(p),signal=e,accept=e)
    return dict(D=d,**{k:replace(d,accept=e&(lag(m)==1)) for k,m in zip('ABC',masks)})


def rivals(x):
    valid,weak=np.zeros_like(x,bool),np.zeros_like(x,bool)
    for g in SETS:
        valid[:,g]=np.isfinite(x[:,g]).all(1,keepdims=True)
        for j in g:
            weak[:,j]=x[:,j]<x[:,[i for i in g if i!=j]].min(1)
    return valid,weak


def rules(p):
    y=p.close[:,:,45]
    i=p.market[:,45,3,None]
    x,_,_=events(p)[0]
    m=np.log(i/lag(i))
    prior=np.log(lag(y)/lag(y,21))-np.log(lag(i)/lag(i,21))
    valid,b=rivals(x)
    raw=valid&np.isfinite(prior)&(x<0)&(x<m)
    a=events(p)[1][2]&(m>0)
    return cohort(p,raw,(a,b,(prior>0)&(x-m<-prior/2)))


def parts(p,x):
    r=x[x['q']>0]
    i,j=r['day']+p.first,r['j']
    available=np.isfinite(p.market[i,r['buy'],0]+p.market[i+r['sell']//54,r['sell']%54,0])
    money,counts,net=[],[],[]
    for h in range(len(SETS)):
        use=SECTOR[j]==h
        money.append(scale(p,r[use]))
        counts.append([np.count_nonzero(m&use&available) for m in (r['day']<p.split,r['day']>=p.split)])
        net.append(r['net'][use].sum()/100)
    return np.array(money),np.array(counts),net


def detail(p,b,arr,cfg):
    extra={}
    d=parts(p,b['D'])[0]
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        assert np.array_equal(x[yes],b['D'][yes])
        a,count,net=parts(p,x)
        delta=a[:,:,0]-d[:,:,0]*a[:,:,1]/d[:,:,1].clip(min=1)
        extra[k]=dict(comparison=normalized(a.sum(0),d.sum(0)),sector=delta.sum(0),groups=net,
                      coverage=(count.min(1)>=5).sum(),omitted=b['D']['net'][~yes].sum()/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,sector=min(t['sector'])>0,
                residual=sum(t['groups'])>max(t['groups']))


def power(k,s):
    return s['extra'][k]['coverage']>=2
