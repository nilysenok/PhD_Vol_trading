"""Early liquidation after a repeat of observable pressure."""
from decimal import Decimal
import numpy as np
from k12dev import past
from series06.rules267 import moves,SLOTS,history
from .rules311 import enter,GROUPS,PAIRS,VARIABLE,details,power,checks as required
from .rules312 import event_counts,FILES as OLD
FILES=(*OLD,'rules312.py')


def execute(p,key,i,j,o,q,paid,cfg,limit):
    if key=='C':
        slot=p.h[i,j]
        w=(slot-10)//3
        z=p.shift[i+1,j,w]
        if z<0 and z<p.threshold[i,j,w]:
            return int(54+slot+cfg.delay)
    if key not in 'AB':
        return limit
    e=p.close[:,j,45]
    r=p.market[:,45,3]
    def weak(t):
        if not (e[t]<e[t-1] and np.isfinite(r[t-1]+r[t])):
            return False
        d=lambda y:Decimal(str(y))
        return d(e[t])*d(r[t-1])<d(e[t-1])*d(r[t])
    for t in range(i+1,i+4):
        if key=='A':
            yes=e[t]<np.min(e[i:t]) and p.rich[t,j]
        else:
            yes=weak(t) and weak(t-1)
        if yes:
            return 54*(t-i)+46
    return limit


def prepare(p):
    z=p.shift=moves(p,SLOTS)
    m,s=history(z)
    p.threshold=m-3*s
    v=(p.low[:,:,43:46]*p.volume[:,:,43:46]).sum(2)
    v[~p.present[:,:,43:46].all(2)]=np.nan
    p.rich=v>past(v,20,40)


def rules(p):
    prepare(p)
    return enter(p,execute)


def detail(p,b,arr,cfg):
    extra=details(p,b)
    for k in 'ABC':
        extra[k].update(event_counts(b[k],b['U']))
    return extra


def checks(k,s):
    t=s['base']['arms']
    return dict(**required(k,s),risk=t[k]['drawdown_pct']<t['U']['drawdown_pct'])
