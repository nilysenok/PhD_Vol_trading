"""Prior location of yesterday's close, before today's shock."""
import numpy as np
from k12dev import past
from .night import events,starts,books,layers,strength as power,band_check as checks
from .rules152 import phases
FILES=('rules152.py','rules139.py')
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def regimes(price):
    a=np.lib.stride_tricks.sliding_window_view(price[:-1],50,axis=0)
    d=np.full_like(price,np.nan)
    w=d.copy()
    d[50:]=a[:,:,-1]-a.mean(axis=2)
    w[50:]=a.std(axis=2,ddof=1)
    return w>0,[d>w,abs(d)<=w,d<-w]


def rules(p):
    z,s,e=events(p)[0]
    c=p.close[:,:,45]
    ok,m=regimes(c)
    p.layer=z<past(z,60,120)-3*s
    p.recovery=starts(p,phases(np.log(c/p.market[:,45,3,None]),e)[2][2])
    return books(p,z,s,starts(p,e)&ok,m)


def detail2(p,b,arr,cfg):
    extra=layers(p,b,arr,cfg)
    assert np.array_equal(sum(arr[k]['net'] for k in 'ABC'),arr['D']['net'])
    for k in 'ABC':
        h=b[k][b[k]['q']>0]
        both=p.recovery[h['day']+p.first,h['j']]
        extra[k].update(recovery=both.sum(),intersect=h['net'][both].sum()/100)
    return extra
