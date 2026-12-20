"""An early trigger cannot depend on the last bar of the waiting period."""
from dataclasses import replace
import numpy as np
from book import price,charge
from .rules268 import (conditions,choose,detail as history,checks,power as enough,
                       MATCH,VARIABLE,PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules268.py')


def trigger(o,y,l,v):
    down=np.flatnonzero(y[:3]<o[:3])
    a=(y[down[-1]]+o[down[-1]])/2 if len(down) else np.inf
    b=o[np.argmax(l[:3]*v[:3])]
    def when(price):
        return next((t+1 for t in range(3,6) if y[t]>price),0)
    c=np.all(l[3:5]>=l[:3].min()) and y[5]>y[4]
    return when(a),when(b),6 if c else 0


def rules(p):
    z,s,_,cases=conditions(p)
    p.entries={}
    d=choose(p,'D',z,s,cases[0])
    entry=p.entries['D']
    p.entries={k:entry+3*d.signal for k in 'ABCD'}
    tests={k:np.zeros_like(d.signal) for k in 'ABC'}
    for i,j in zip(*np.where(d.signal)):
        start=entry[i,j]-3
        ix=np.s_[i,j,start:start+6]
        for k,t in zip('ABC',trigger(p.open[ix],p.close[ix],p.low[ix],p.volume[ix])):
            if t:
                tests[k][i,j]=True
                p.entries[k][i,j]=start+t
    return dict(D=d,**{k:replace(d,accept=m) for k,m in tests.items()})


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    for k,x in b.items():
        gain=np.zeros(2,np.int64)
        count=np.zeros(2,int)
        for r in x[x['q']>0]:
            i,j=r['day']+p.first,r['j']
            o=p.open[i,j,p.entries['D'][i,j]-3+cfg.delay]
            if np.isfinite(o):
                t=int(r['day']>=p.split)
                a,w=[sum(charge(int(r['q']),price(v,cfg.bp))) for v in (o,r['o'])]
                gain[t]+=a-w
                count[t]+=1
        extra[k].update(deferred=gain/100,prior_price=count)
    return extra


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['paired'])>=20
