"""Limit notional by yesterday's joint observations."""
from dataclasses import replace
import numpy as np
from k12dev import cap,past
from book import execute
from series02.daily import lag
from series02.legs import fund
from .night import info,normal
from .rules161 import recovery,GROUPS,PAIRS,FILES as HISTORY
FILES=(*HISTORY,'rules161.py','../series02/legs.py')


def weights(p,k):
    evening=cap(p,k)
    def obs(t):
        return np.where(p.present[:,:,53],p.low[:,:,t]*p.volume[:,:,t],np.nan)
    pairs=past(np.minimum(lag(obs(k)),obs(8)),20,40)
    misses=sum(lag(~p.present[:,:,8],i) for i in range(1,21))
    ratio=lambda x:np.nan_to_num((x/evening).clip(0,1))
    return dict(A=ratio(cap(p,8)),B=ratio(pairs),C=np.where(misses>=2,.5,1.),D=np.ones_like(evening))


def rules(p):
    u=recovery(p)
    p.hold=u.signal
    p.fractions=[weights(p,t) for t in (46,47)]
    return {k:replace(u,budget='legs',weight=w) for k,w in p.fractions[0].items()}


def trade(p,r,cfg):
    def assemble(money):
        return {k:[execute(p,replace(v,budget='past',weight=p.fractions[cfg.delay][k]),cfg,money,True)]
                for k,v in r.items()}
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        assert (x['q']<=y['q']).all()
        w=np.minimum(x['debit'],y['debit'])
        v=w*(x['net']/x['debit'].clip(min=1)-y['net']/y['debit'].clip(min=1))
        m=[x['day']<p.split,x['day']>=p.split]
        extra[k]=dict(**info(p,x),equal=[v[g].sum()/100 for g in m],
                      lost=((x['q']==0)&(y['q']>0)).sum(),spared=(y['debit']-x['debit']).sum()/100)
    return extra


def checks(k,s):
    t=s['base']['arms']
    return dict(**normal(k,s),pressure=t[k]['over_sell']<t['D']['over_sell'])
