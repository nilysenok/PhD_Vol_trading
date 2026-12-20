"""The group of simultaneous orders is measured at decision time, before delayed fills."""
import numpy as np
from k12dev import NAMES,past,cap
from rules81 import SECTORS
from .crowd import (FILES,VARIABLE,GROUPS,PAIRS,trade,detail as summary,coverage,make,mask)

OTHERS={NAMES.index(n):{NAMES.index(m) for m in g.split() if m!=n} for g in SECTORS for n in g.split()}


def choice(p,k,i,ready,owners,cfg):
    if k in 'XT':
        return set()
    if k!='B':
        return set(ready)
    return {j for j in ready if int(ready[j]['q'])*100<=cfg.participation*p.vol8[i,j]}


def before(p,k,a,cfg,owners):
    d,j=int(a['day']),int(a['j'])
    h=int(p.entries[k][p.first+d,j])
    known=set()
    for name,x in owners.items():
        elapsed=(d-int(x['day']))*54+h
        if int(x['buy'])<elapsed and (x['sell']<0 or int(x['sell'])>=elapsed):
            known.add(name)
    a['occupied']=mask(known)
    a['cohort']=np.count_nonzero(p.entries[k][p.first+d]==h)
    a['effective']=.5 if k=='C' and known&OTHERS.get(j,set()) else 1.


def reduced(p,k,i,j,cfg,v):
    if k!='A':
        return v
    h=p.entries[k][i,j]
    ids=p.entries[k][i]==h
    return np.min(cap(p,int(h)+cfg.delay,cfg.upper)[i,ids])


def install(p):
    p.extra_fields.extend([('occupied','i4'),('cohort','i2'),('effective','f8')])
    p.vol8=past(np.where(p.present[:,:,-1],p.volume[:,:,8],np.nan),20,40)
    p.pre_buy,p.adjust,p.ceiling=before,True,reduced


def rules(p):
    out=make(p,choice)
    install(p)
    return out


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg)
    for k in 'ABC':
        x,y=b[k],b['U']
        z[k].update(amount_changes=[((x['q']!=y['q'])&m).sum() for m in
                                  (x['day']<p.split,x['day']>=p.split)],
                    simultaneous=(x['cohort']>1).sum(),partial=(x['effective']<1).sum())
    return z


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'TUX') and min(t['changes' if k=='B' else 'amount_changes'])>=10


def checks(k,s):
    z=s['base']['extra']
    def better(sc):
        a,b=[s[sc]['arms'][h] for h in (k,'U')]
        return a['over_buy']+a['over_sell']<b['over_buy']+b['over_sell'] and a['annual_pct']>=b['annual_pct']
    return dict(cash=min(np.subtract(z[k]['adjusted'],z['U']['adjusted']))>0,frequent=min(z[k]['frequent'])>0,
                scaled=min(z[k]['scaled'])>0,pressure=all(better(sc) for sc in ('base','m50','m100')))
