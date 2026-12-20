"""Ordinary time, opposite pressure and a simultaneous peer on a shared budget."""
import numpy as np
from k12dev import past
from series02.daily import lag
from series05.rules230 import strongest
from series06.rules267 import SLOTS,moves,history
from series06.rules268 import conditions
from .evening import create,detail_common,common_checks,coverage,FILES,VARIABLE,MATCH

GROUPS=[tuple(g) for g in ('ADT','BV','CU','W')]
PAIRS=[(k,d,0.) for k,d in zip('ABC','TVU')]


def pair(p,a,leaders):
    e=p.close[:,:,45]
    y=lag(e)
    growth=y/lag(e,50)
    good=leaders&(e>=y)
    c=np.zeros_like(a)
    u=c.copy()
    p.peer={}
    until=np.full(17,-1)
    for i in range(p.first,len(a)-4):
        sellers=np.flatnonzero(a[i]&(e[i]<y[i]))
        others=np.flatnonzero(good[i])
        if len(sellers) and len(others):
            j=sellers[np.argmin(e[i,sellers]/y[i,sellers])]
            v=others[np.argmin(abs(growth[i,others]-growth[i,j]))]
            if max(until[j],until[v])<i:
                c[i,j]=u[i,v]=True
                p.peer['C',i,j]=v
                p.peer['U',i,v]=j
                until[j]=until[v]=i+4
    return c,u


def tag(p,key,row,cfg,earlier):
    d,j=row['day'],row['j']
    row['pair_id']=d+1 if key in 'CU' else 0
    row['mate']=p.peer[key,d+p.first,j] if key in 'CU' else -1


def build(p,masks):
    out=create(p,masks)
    for k,r in out.items():
        if k not in 'CU':
            for i,j in zip(*np.where(r.signal)):
                p.peer[k,i,j]=j
    p.extra_fields.extend([('pair_id','i4'),('mate','i2')])
    p.prepare=tag
    return out


def rules(p):
    z,s,u,cases=conditions(p)
    m,_=history(z)
    fall=cases[0]
    e=p.close[:,:,45]
    strong=strongest(e)
    prior=moves(p,SLOTS-3)+moves(p,SLOTS-6)
    valid=strong[:,:,None]&(s>0)&(u>0)&np.isfinite(prior+z)
    gain=valid&(z>0)&(z>m+3*s)
    i,j=np.indices(e.shape)
    a=fall.any(2)&(e<p.open[i,j,SLOTS[fall.argmax(2)]])
    t=valid.all(2)&~fall.any(2)&np.isfinite(e)
    cash=sum(p.low[:,:,SLOTS+k]*p.volume[:,:,SLOTS+k] for k in range(3))
    cash[~np.isfinite(z)]=np.nan
    active=cash>past(cash.reshape(len(z),-1),60,120).reshape(z.shape)
    end=p.close[:,:,SLOTS+2]
    b=(fall&active&(end>=e[:,:,None])).any(2)
    v=(gain&active&(end<=e[:,:,None])).any(2)
    c,u=pair(p,a,strong)
    return build(p,dict(A=a,B=b,C=c,D=a,T=t,U=u,V=v,W=(i-p.first+j*3)%26==0))


def detail(p,b,arr,cfg):
    extra=detail_common(p,b,PAIRS)
    x,y=b['C'],b['U']
    for k in ('day','buy','limit','pair_id'):
        assert np.array_equal(x[k],y[k])
    assert np.array_equal(x['j'],y['mate']) and np.array_equal(y['j'],x['mate'])
    both=(x['q']>0)&(y['q']>0)
    def rate(v):
        i=v['day']+p.first
        return v['net']/v['debit'].clip(min=1)-p.market[i+4,v['sell']%54,0]/p.market[i,v['buy'],0]+1
    diff=np.minimum(x['debit'],y['debit'])*(rate(x)-rate(y))
    halves=[both&np.isfinite(diff)&m for m in (x['day']<p.split,x['day']>=p.split)]
    extra['C'].update(matches=[m.sum() for m in halves],matched=[diff[m].sum()/100 for m in halves],
                      only_left=((x['q']>0)&~both).sum(),only_right=((y['q']>0)&~both).sum())
    return extra


def checks(k,s):
    return dict(**common_checks(k,s),paired=k!='C' or min(s['base']['extra'][k]['matched'])>0)


def power(k,s):
    return coverage(s,dict(A='TW',B='VW',C='UW')[k]) and (k!='C' or min(s['extra'][k]['matches'])>=20)
