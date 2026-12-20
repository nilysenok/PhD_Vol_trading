"""Only previous closes classify the issuer. H is never used in trading."""
import numpy as np
from series02.daily import lag
from series04.rules178 import recovery,FILES as OLD
from series04.rules180 import scale,normalized
from series05.rules230 import strongest
from series06.rules267 import SLOTS,moves,history
from series06.rules268 import pooled
from .evening import create,detail_common,common_checks,coverage,FILES as PRIOR,VARIABLE,MATCH
FILES=(*PRIOR,*OLD,'../series04/rules178.py')
GROUPS=[tuple('ABCDTU'),('H',)]
PAIRS=[(k,'U',0.) for k in 'ABC']


def groups(p):
    y=p.close[:,:,45]
    low=lag(y)/lag(y,21)
    rank=low.argsort(axis=1,kind='stable').argsort(axis=1)<8
    a=rank&np.isfinite(low).all(1)[:,None]
    v=np.log(y/p.market[:,45,3,None])
    avg=np.full_like(v,np.nan)
    avg[19:]=np.lib.stride_tricks.sliding_window_view(v,20,axis=0).mean(2)
    b=(lag(v)>lag(avg))&(lag(v,6)<=lag(avg,6))
    w=np.lib.stride_tricks.sliding_window_view(y[:-1],50,axis=0)
    mean=np.full_like(y,np.nan)
    mean[50:]=w.mean(2)
    m=np.minimum(lag(y),lag(y,2))
    c=(lag(y)<mean)&(m>lag(m,2))&(lag(m,2)>lag(m,4))
    leaders=strongest(y)
    return [t&np.isfinite(mean)&~leaders for t in (a,b,c)],leaders


def discounts(p):
    z=moves(p)
    m,s=history(z)
    _,r=pooled(z)
    good=(s>0)&(r>0)&np.isfinite(moves(p,SLOTS-3)+moves(p,SLOTS-6))
    yes=good&(z<0)&(z<m-3*s)
    i,j=np.indices(yes.shape[:2])
    return yes.any(2)&(p.close[:,:,45]<p.open[i,j,SLOTS[yes.argmax(2)]])


def rules(p):
    masks,strong=groups(p)
    a=discounts(p)
    return create(p,dict(A=masks[0]&a,B=masks[1]&a,C=masks[2]&a,
                  D=a,T=a&strong,U=a,H=recovery(p).signal),short='H')


def overlap(p,x,h):
    y=h[h['q']>0]
    hit=np.zeros(len(x),bool)
    low=y['day']*54+y['buy']
    high=y['day']*54+y['sell']
    for i in np.flatnonzero(x['q']):
        a=x[i]
        t=int(a['day'])*54
        hit[i]=np.any((y['j']==a['j'])&(low<t+int(a['sell']))&(high>t+int(a['buy'])))
    free=[(x['q']>0)&~hit&m for m in (x['day']<p.split,x['day']>=p.split)]
    return dict(shared=hit.sum(),attained=x['net'][hit].sum()/100,other=[m.sum() for m in free],
                rest=[x['net'][m].sum()/100 for m in free],losses=[(x['net'][m]<0).sum() for m in free])


def detail(p,b,arr,cfg):
    extra=detail_common(p,b,PAIRS)
    for k in 'ABC':
        extra[k].update(**overlap(p,b[k],b['H']),leaders=normalized(scale(p,b[k]),scale(p,b['T'])))
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    return dict(**common_checks(k,s),past=min(z['leaders'])>0,apart=min(z['rest'])>0,
                money=t['arms'][k]['net']>t['arms']['T']['net'])


def power(k,s):
    return coverage(s,'UT') and min(s['extra'][k]['other'])>=20
