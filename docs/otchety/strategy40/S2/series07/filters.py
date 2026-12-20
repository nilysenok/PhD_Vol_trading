"""Measure the net cost of skipping preassigned evening orders."""
from dataclasses import replace
import numpy as np
from book import charge,price
from .late import build,fall,VARIABLE,MATCH,coverage,common_checks
from .evening import detail_common
from .rules315 import overlap
from .rules318 import origin,GROUPS,PAIRS,FILES as OLD
FILES=(*OLD,'rules318.py')


def filter_orders(p,signal,allowed,slot=51,overnight=False):
    rules=build(p,{slot:dict.fromkeys('ABCU',signal)})
    for k in 'ABCU':
        r=rules[k]
        anchor=np.full_like(r.anchor,62) if overnight else r.anchor
        rules[k]=replace(r,accept=r.accept&allowed.get(k,True),anchor=anchor)
    return rules


def misses(p,x,u):
    assert np.array_equal(x['day'],u['day']) and np.array_equal(x['j'],u['j'])
    bought=x['q']>0
    assert np.array_equal(x[bought],u[bought])
    other=~bought&(u['q']>0)
    clean=other&~(u['over_in']|u['over_out'])
    halves=x['day']<p.split,x['day']>=p.split
    pos=other&(u['net']>=0)
    neg=other&(u['net']<0)
    return dict(skip=[(other&h).sum() for h in halves],lost=[u['net'][pos&h].sum()/100 for h in halves],
                spared=[-u['net'][neg&h].sum()/100 for h in halves],
                gone=[u['net'][clean&h].sum()/100 for h in halves],
                unavailable=(u['q']==0).sum(),skipped_loss=neg.sum(),skipped_nonnegative=pos.sum())


def decomposition(p,x,y,cfg):
    earlier={(t['day'],t['j']):t for t in y if t['q']}
    sums=np.zeros((2,3),np.int64)
    for a in x[x['q']>0]:
        r=earlier.get((a['day'],a['j']))
        if r is not None:
            q=int(min(a['q'],r['q']))
            def credit(row):
                cost,fee=charge(q,price(row['x'],-cfg.bp))
                return cost-fee
            quote=sum(charge(q,price(r['o'],cfg.bp)))-sum(charge(q,price(a['o'],cfg.bp)))
            term=credit(a)-credit(r)
            sums[int(a['day']>=p.split)]+=[quote,term,int(a['net']-r['net'])-quote-term]
    return sums/100


def detail(p,b,arr,cfg):
    extra=detail_common(p,b,PAIRS)
    for k in 'ABC':
        x,y=b[k],b['X']
        extra[k].update(**overlap(p,x,y),**origin(p,x,y),matched=decomposition(p,x,y,cfg),
                        **misses(p,x,b['U']))
    return extra


def power(k,s):
    z=s['extra'][k]
    return coverage(s,'U') and min(z['skip'])>=10 and min(z['paired'])>=20
