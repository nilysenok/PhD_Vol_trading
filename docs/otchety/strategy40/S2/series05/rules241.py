"""Size before seeing the first execution price."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from k12dev import past,cap
from book import price
from .rules240 import GROUPS,PAIRS,VARIABLE,relative,scale,normalized,morning,FILES as PRIOR

FILES=(*PRIOR,'rules240.py')


def submit(p,key,i,j,k,budget,lot,cfg,row):
    assert k>1
    guard=Decimal(str(p.close[i,j,1]))*Decimal('1.005')
    q=int(budget//(price(guard,cfg.bp)*lot))*lot
    if key=='B':
        ceiling=p.shares[k][i,j]
        if not np.isfinite(ceiling):
            row['status']='no_budget'
            return None
        volume=min(ceiling,p.volume[i,j,1])
        q=min(q,int(Decimal(str(volume))*cfg.participation*cfg.fraction//(10000*lot))*lot)
    row['posted']=q
    if not q:
        row['status']='sub_lot'
        return None
    if not p.present[i,j,k]:
        row['status']='no_open'
        return None
    o=p.open[i,j,k]
    if Decimal(str(o))>guard:
        row['status']='guard'
        return None
    return o,price(o,cfg.bp),q


def rules(p):
    n=morning(p)
    e=n.signal&(p.close[:,:,1]<p.close[:,:,0])
    d=replace(n,signal=e,accept=e)
    p.entries={k:np.full(e.shape,8 if k=='C' else 2) for k in 'ABCD'}
    p.shares={k:past(np.where(p.present[:,:,-1],p.volume[:,:,k],np.nan),20,40) for k in (2,3)}
    p.submit=submit
    p.order_type=lambda key,r:'market'
    p.extra_fields=[('posted','i8')]
    return dict(A=d,B=d,C=replace(d,entry=8,accept=e&(cap(p,8)>cap(p,2))),D=d)


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        guard=x['status']=='guard'
        assert (x['q'][guard]==0).all() and (x['q'][x['q']>0]==x['posted'][x['q']>0]).all()
        changed=x['q']!=b['A']['q']
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,y)),guard=guard.sum(),
                      skipped=y['net'][guard].sum()/100,
                      changes=[(m&changed).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                      **relative(p,x,y,cfg))
    return extra


def checks(k,s):
    t=s['base']
    return dict(scaled=k=='A' or min(t['extra'][k]['comparison'])>0,
                pressure=k!='B' or t['arms'][k]['over_buy']<t['arms']['A']['over_buy'])


def power(k,s):
    return k!='B' or min(s['extra'][k]['changes'])>=10
