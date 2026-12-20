"""Two fixed controls on the identical quantity, plus interest by actual nights."""
import numpy as np
from k12dev import past
from .rules282 import (common,detail as summary,checks as required,power as enough,
                       VARIABLE,PAIRS,FILES as OLD)
FILES=(*OLD,'rules282.py')
GROUPS=[tuple('ABCDT')]


def setup(p):
    t=(p.low[:,:,1:43]*p.volume[:,:,1:43]).reshape(*p.close.shape[:2],14,3).sum(3)
    p.turn=t
    p.normal=past(t.reshape(len(t),-1),60,120).reshape(t.shape)


def execute(p,key,i,j,o,q,paid,cfg,limit):
    if key=='D':
        return limit
    e=p.entries[key][i,j]
    t=(e-4)//3
    m=p.normal[i,j,t]
    if key=='T' or not np.isfinite(m):
        return 62
    v=p.turn[i,j,t]
    if key=='C':
        prev=p.close[i,j,e-4]
        ok=p.close[i,j,e-1]<prev<p.open[i,j,e-6] and v<p.turn[i,j,t-1]
        return limit if ok else 62
    if v>=m:
        return 62
    if key=='B':
        for h in range(1,4):
            if p.turn[i+h,j,t]>=m:
                return h*54+e+cfg.delay
    return limit


def rules(p):
    r=common(p)
    p.entries['T']=p.entries['D'].copy()
    setup(p)
    p.execute=execute
    return dict(**r,T=r['D'])


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    ref=b['T']
    for k,x in b.items():
        valid=x['q']>0
        diff=x['net']-ref['net']
        change=valid&(x['sell']!=ref['sell'])
        interest=np.zeros(2)
        for v in x[change]:
            d=int(v['day'])
            h=int(v['sell'])//54
            interest[int(d>=p.split)]+=v['debit']*p.rf[d+2:d+h+1].sum()/100
        parts=(x['day']<p.split,x['day']>=p.split)
        money=np.array([diff[mask].sum()/100 for mask in parts])
        extra[k].update(longer=[(change&mask).sum() for mask in parts],
                        cost_more=interest,short=money,after=money-interest)
    return extra


def checks(k,s):
    return dict(**required(k,s),after=min(s['base']['extra'][k]['after'])>0)


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['longer'])>=10
