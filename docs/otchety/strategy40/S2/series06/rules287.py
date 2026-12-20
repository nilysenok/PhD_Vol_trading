"""Only earlier turnover can lower an order cap."""
import numpy as np
from k12dev import cap
from .rules267 import detail as history,shocks,checks as required,power as enough,MATCH,SLOTS
from .rules282 import common,VARIABLE,PAIRS,GROUPS,FILES as OLD
FILES=(*OLD,'rules282.py')


def ceiling(p,key,i,j,cfg,normal):
    if key=='D' or not np.isfinite(normal):
        return normal
    if key=='A':
        return np.minimum(normal,cap(p,8,cfg.upper)[i,j])
    price=p.high if cfg.upper else p.low
    if key=='C':
        e=p.entries[key][i,j]
        w=(price[i,j,e-6:e]*p.volume[i,j,e-6:e]).reshape(2,3).sum(1)
        return normal if w.min()>=3*normal else 0
    ix=np.arange(i-120,i)
    slots=p.historical[ix,j]
    days=ix[(slots>0)&p.present[ix,j,53]]
    actual=p.historical[days,j]+cfg.delay
    v=price[days,j,actual]*p.volume[days,j,actual]
    valid=v[np.isfinite(v)]
    return min(normal,np.sort(valid[-5:])[1]) if len(valid)>=5 else normal


def rules(p):
    u=shocks(p)[2]
    p.historical=np.where(u.any(2),SLOTS[u.argmax(2)]+3,0)
    p.ceiling=ceiling
    return common(p)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['D']
    for k,x in b.items():
        valid=x['q']>0
        assert np.all(x['q']<=ref['q'])
        for label in ('buy','sell','o','x'):
            assert np.array_equal(x[label][valid],ref[label][valid])
        clean=valid&~(x['over_in']|x['over_out'])
        change=x['q']<ref['q']
        parts=(x['day']<p.split,x['day']>=p.split)
        extra[k].update(quantity=[(change&m).sum() for m in parts],clean=x['net'][clean].sum()/100,
                        skipped=ref['net'][~valid].sum()/100,debit=x['debit'].sum()/100)
    return extra


def checks(k,s):
    def smaller(a):
        return a['over_buy']+a['over_sell']
    def improve(t):
        a,b=t['arms'][k],t['arms']['D']
        return (a['net']>=b['net'] and smaller(a)<smaller(b) and
                2*t['extra'][k]['count']>=t['extra']['D']['count'])
    return dict(**required(k,s),capacity=all(improve(s[sc]) for sc in ('base','m50','m100')))


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['quantity'])>=10
