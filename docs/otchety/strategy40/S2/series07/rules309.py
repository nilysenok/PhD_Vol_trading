"""One order after the first observed crossing with a contemporaneous control."""
from decimal import Decimal
import numpy as np
from .orders import source,coverage
from .across import move,ordered,compare,parts,crosses
from .rules308 import PAIRS,MATCH,VARIABLE,FILES as PRIOR

FILES=(*PRIOR,'rules308.py')
GROUPS=[tuple('ABCDTUVW')]


def choices(p,i,j):
    e=p.close[i,j,45]
    y=p.close[i+1,j]
    g=y[0]
    a=next((t+1 for t in range(1,8) if g>e and y[t]<e),0)
    b=next((t+1 for t in range(1,8) if g<e and y[t]>=g),0)
    c=0
    yesterday=p.market[i,45,3]
    if p.open[i+1,j,1]<e and p.market[i+1,1,0]>yesterday:
        d=lambda v:Decimal(str(v))
        for t in range(1,8):
            idx=p.market[i+1,t,3]
            if np.isfinite(y[t]+idx) and d(y[t])*d(yesterday)>=d(e)*d(idx):
                c=t+1
                break
    return a,b,c


def rules(p):
    src,h=source(p)
    times=dict(D=h,T=h,U=46,V=2,W=8)
    allow={}
    for k in 'ABC':
        times[k]=np.full(h.shape,8)
        allow[k]=np.zeros_like(src.signal)
    for i,j in zip(*np.where(src.signal)):
        for k,r in zip('ABC',choices(p,i,j)):
            if r:
                times[k][i,j]=r
                allow[k][i,j]=True
    return move(p,src,times,dict.fromkeys('ABCVW',1),allow)


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg,PAIRS)
    u,v=ordered(b['U']),ordered(b['V'])
    for k in 'ABCV':
        x=ordered(b[k])
        extra[k].update(evening=compare(p,x,u,cfg),to_morning=crosses(p,x,v))
    for k in 'ABC':
        x=ordered(b[k])
        extra[k].update(last=compare(p,x,ordered(b['W']),cfg),
                        times=[((x['buy']==e+cfg.delay)&(x['q']>0)).sum() for e in range(2,9)])
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    return dict(last=min(z['last']['scaled'])>0,scaled=min(z['scaled'])>0,
                money=min(np.subtract(t['arms'][k]['halves'],t['arms']['W']['halves']))>0)


def power(k,s):
    z=s['extra'][k]
    return (coverage(s,'DTUVW') and min(z['paired']+z['last']['paired'])>=20
            and min(z['changes']+z['last']['changes'])>=10)
