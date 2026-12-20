"""One-bar order, posted before observing price or quantity at its execution."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from k12dev import past
from book import price,cents,charge
from .longbook import PAIRS
from .rules193 import rules as fixed,FILES as PRIOR

FILES=(*PRIOR,'rules193.py')
GROUPS=[tuple('ABCD'),('U',)]


def submit(p,key,i,j,k,budget,lot,cfg,row):
    assert k>45
    e=Decimal(str(p.close[i,j,45]))
    passive=key in 'BU'
    guard=e if passive else e*Decimal('1.005')
    px=guard if passive else guard*(10000+cfg.bp)/10000
    q=int(budget//(px*lot))*lot
    if key=='C':
        cap=p.shares[i,j]
        if not np.isfinite(cap):
            row['status']='no_budget'
            return None
        q=min(q,int(Decimal(str(cap))*cfg.participation*cfg.fraction//(10000*lot))*lot)
    row['posted']=q
    if not q:
        row['status']='sub_lot'
        return None
    if not p.present[i,j,k]:
        row['status']='no_open'
        return None
    o=p.open[i,j,k]
    if passive:
        if p.low[i,j,k]>=float(e) or (key=='U' and o>=float(e)):
            row['status']='no_fill'
            return None
        return float(e),e,q
    if Decimal(str(o))>guard:
        row['status']='guard'
        return None
    return o,price(o,cfg.bp),q


def rules(p):
    d=fixed(p)['A']
    p.shares=np.minimum(*[past(np.where(p.present[:,:,-1],p.volume[:,:,k],np.nan),20,40)
                          for k in (2,8)])
    p.submit=submit
    p.extra_fields=[('posted','i8')]
    return {k:replace(d) for k in 'ABCDU'}


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABCU':
        x=b[k]
        retained=x['q']>0
        q=np.minimum(x['q'],d['q'])
        a=x['day'][retained]+p.first
        raw=p.open[a,x['j'][retained],x['buy'][retained]]
        saved=0
        if k in 'BU':
            for r in x[retained]:
                saved+=sum(charge(int(r['q']),price(r['o'],cfg.bp)))-sum(charge(int(r['q']),price(r['o'],0)))
        extra[k]=dict(omitted=d['net'][~retained].sum()/100,
                      entry=((d['o']-x['o'])*q).sum(),below=(raw<x['o'][retained]).sum(),saved=saved/100,
                      changed=[((x['q']!=b['A']['q'])&m).sum() for m in (x['day']<p.split,x['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']['arms']
    return dict(pressure=k!='C' or t[k]['over_sell']<t['A']['over_sell'])


def power(k,s):
    return k!='C' or min(s['extra'][k]['changed'])>=10
