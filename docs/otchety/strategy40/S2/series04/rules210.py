"""One calendar anchor, two possible exits after the recovery, and a fixed midday."""
from dataclasses import replace
import numpy as np
from book import price,charge
from .longbook import GROUPS,PAIRS
from .rules209 import rules as earlier,FILES as PRIOR

FILES=(*PRIOR,'rules209.py')


def deadlines(y,e):
    a=np.full(e.shape,224)
    c=a.copy()
    for i,j in zip(*np.where(e)):
        hit=np.flatnonzero(y[i:i+4,j]>y[i-1,j])
        if len(hit):
            a[i,j]=54*(1+hit[0])+1
            if hit[0]>0:
                c[i,j]=54*hit[0]+46
    return a,c


def rules(p):
    d=earlier(p)['C']
    y=p.close[:,:,45]
    a,c=deadlines(y,d.signal)
    p.early=lambda p,k,i,j,o,q,cfg:k=='C' and y[i,j]>y[i-1,j]
    p.quick=46
    p.fallback=True
    return dict(D=d,A=replace(d,anchor=a),B=replace(d,anchor=np.full_like(a,241)),
                C=replace(d,anchor=c))


def moved(p,r,cfg):
    h,t=divmod(int(r['due']),54)
    i,j=int(r['day'])+p.first+h,r['j']
    prices=p.open[i,j,t+1:53]
    use=prices[np.isfinite(prices)]
    if not len(use):
        return np.nan
    gross,fee=charge(int(r['q']),price(use[0],-cfg.bp))
    _,prev=charge(int(r['q']),price(r['x'],-cfg.bp))
    return r['net']+gross-fee-r['credit']+prev


def detail(p,b,arr,cfg):
    extra={}
    money={k:np.array([moved(p,v,cfg) if v['q']>0 else np.nan for v in x]) for k,x in b.items()}
    for k,x in b.items():
        d=b['D']
        for field in ('day','j','q','debit','o','buy'):
            assert np.array_equal(x[field],d[field])
        delta=money[k]-money['D']
        mask=[np.isfinite(delta)&m for m in (x['day']<p.split,x['day']>=p.split)]
        extra[k]=dict(comparison=[delta[v].sum()/100 for v in mask],pairs=[v.sum() for v in mask],
                      same=((x['sell']<54)&(x['q']>0)).sum(),missing=((x['q']>0)&~np.isfinite(delta)).sum(),
                      miss=x['early_miss'].sum())
    return extra


def checks(k,s):
    return dict(exit_only=min(s['base']['extra'][k]['comparison'])>0)


def power(k,s):
    return min(s['extra'][k]['pairs'])>=20
