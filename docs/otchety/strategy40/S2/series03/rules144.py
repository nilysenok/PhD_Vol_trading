"""Decompose negative log moves at bar boundaries."""
import numpy as np
from k12dev import past
from series02.daily import lag
from .night import events,starts,books,layers,strength as power,band_check as checks
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def split(o,c,ref):
    prev=np.concatenate((ref[:,:,None],c[:,:,:-1]),axis=2)
    gaps=np.maximum(np.log(prev/o),0)
    declines=np.maximum(np.log(o/c),0)
    h,j=declines.sum(2),gaps.sum(2)
    big=3*declines.max(2)>=h
    return [(h>j)&~big,j>=h,(h>j)&big],(2*gaps[:,:,0]>=j)&(j>0)


def rules(p):
    z,s,e=events(p)[0]
    masks,p.initial=split(p.open[:,:,1:46],p.close[:,:,1:46],lag(p.close[:,:,45]))
    active=starts(p,e)&p.present[:,:,1:46].all(2)
    p.layer=z<past(z,60,120)-3*s
    return books(p,z,s,active,masks)


def detail2(p,b,arr,cfg):
    extra=layers(p,b,arr,cfg)
    assert np.array_equal(sum(arr[k]['net'] for k in 'ABC'),arr['D']['net'])
    y=b['B'][b['B']['q']>0]
    yes=p.initial[y['day']+p.first,y['j']]
    extra['B'].update(initial=yes.sum(),money=y['net'][yes].sum()/100)
    return extra
