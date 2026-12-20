"""Specify the maximum opening price and the entire quantity before reading O."""
from decimal import Decimal
import numpy as np
from book import price
from .rules287 import (common,detail as history,required,power as enough,
                       MATCH,VARIABLE,PAIRS,GROUPS,FILES as OLD)
FILES=(*OLD,'rules287.py')


def submit(p,key,i,j,k,budget,lot,cfg,row):
    e=int(p.entries[key][i,j])
    assert e+cfg.delay==k
    y=p.close[i,j,e-1]
    guard=Decimal(str(y))*Decimal('1.005')
    if key=='B':
        guard=Decimal(str(p.high[i,j,e-3:e].max()))
    elif key=='C' and y<p.close[i,j,e-4]<p.open[i,j,e-6]:
        guard=Decimal(str(y))
    q=int(budget//(price(guard,cfg.bp)*lot))*lot
    row['posted'],row['guard']=q,float(guard)
    if not q:
        row['status']='sub_lot'
        return None
    if not p.present[i,j,k]:
        row['status']='no_open'
        return None
    x=p.open[i,j,k]
    if Decimal(str(x))>guard:
        row['status']='guard'
        return None
    return x,price(x,cfg.bp),q


def rules(p):
    p.extra_fields=[('posted','i8'),('guard','f8')]
    p.market_only=True
    p.submit=submit
    return common(p)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['D']
    assert not ref['guard'].any() and not ref['posted'].any()
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        assert np.array_equal(x['q'][yes],x['posted'][yes])
        assert (x['o'][yes]<=x['guard'][yes]).all()
        change=x['q']!=b['A']['q']
        delta=(x['net'][yes]-ref['net'][yes]).sum()
        extra[k].update(protected=(x['status']=='guard').sum(),missing_o=(x['status']=='no_open').sum(),
                        difference=[(m&change).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                        size=delta/100)
    return extra


def checks(k,s):
    return dict(**required(k,s),pressure=all(s[h]['arms'][k]['over_buy']<=s[h]['arms']['D']['over_buy']
                                            for h in ('base','m50','m100')))


def power(k,s):
    return enough(k,s) and (k!='C' or min(s['extra'][k]['difference'])>=10)
