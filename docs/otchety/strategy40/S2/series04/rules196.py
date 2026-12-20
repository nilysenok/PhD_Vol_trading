"""Additional early liquidation channels after the first morning."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from .longbook import GROUPS,PAIRS
from .rules193 import rules as fixed,FILES as PRIOR

FILES=(*PRIOR,'rules193.py','../rules81.py')


def limits(p,t,j):
    y=p.close[:,:,45]
    i=p.market[:,45,3]
    v=y[t-5:t,j]
    high=i[t-5:t].max()
    a=(i[t]<high)&(i[t+1:t+5]>=high)
    z=y[t+1:t+5,j]
    b=(y[t,j]<v.min())&(z>=v.min())&(z<=v.max())
    c=np.zeros(4,bool)
    for group in SECTORS:
        ids=[NAMES.index(h) for h in group.split()]
        if j in ids:
            w=np.log(y[t:t+5,ids]/y[t-1,ids])
            span=w.max(1)-w.min(1)
            c=(span[0]>0)&(np.diff(span)<0)
    return [min([278]+[54*(h+1)+46 for h in np.flatnonzero(m)]) for m in (a,b,c)]


def rules(p):
    d=fixed(p)['A']
    books={k:replace(d,anchor=d.anchor.copy()) for k in 'ABCD'}
    for t,j in zip(*np.where(d.signal&(d.anchor>56))):
        for k,r in zip('ABC',limits(p,t,j)):
            books[k].anchor[t,j]=min(d.anchor[t,j],r)
    return books


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABC':
        x=b[k]
        for field in ('day','j','q','debit','o','buy'):
            assert np.array_equal(x[field],d[field])
        assert (x['sell']<=d['sell']).all()
        early=x['sell']<d['sell']
        growing=early&(x['x']<d['x'])
        extra[k]=dict(early=[(early&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                      loss=(early&(x['x']<x['o'])).sum(),recoveries=growing.sum(),
                      forgone=(d['net']-x['net'])[growing].sum()/100)
    return extra
