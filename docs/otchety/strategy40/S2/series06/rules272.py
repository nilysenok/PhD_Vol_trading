"""An identical opportunity and quantity, only accept differs."""
from dataclasses import replace
import numpy as np
from k12dev import past
from .rules268 import (conditions,choose,detail as history,checks as required,power as enough,
                       MATCH,VARIABLE,PAIRS,GROUPS,SLOTS,FILES as OLD)
FILES=(*OLD,'rules268.py')


def filter_first(p,z,s,d,tests):
    p.entries={}
    control=choose(p,'D',z,s,d)
    p.entries={k:p.entries['D'].copy() for k in 'ABCD'}
    out={'D':control}
    ii,jj=np.where(control.signal)
    t=d.argmax(2)[ii,jj]
    for k,b in zip('ABC',tests):
        accept=np.zeros_like(control.signal)
        accept[ii,jj]=b[ii,jj,t]
        out[k]=replace(control,accept=accept)
    return out


def activity(v,m):
    x=v[:,:,:-2].sum(-1)
    y=v[:,:,1:-1].sum(-1)
    w=v[:,:,2:].sum(-1)
    a=w>2*m[:,:,2:]
    b=(x<m[:,:,:-2])&(y<m[:,:,1:-1])&(w>2*np.maximum(x,y))
    c=v[:,:,2:,2]>v[:,:,2:,:2].max(-1)
    return a,b,c


def rules(p):
    z,s,_,cases=conditions(p)
    slots=np.arange(1,43).reshape(14,3)
    v=p.low[:,:,slots]*p.volume[:,:,slots]
    m=past(v.sum(-1).reshape(len(v),-1),60,120).reshape(v.shape[:3])
    return filter_first(p,z,s,cases[0],activity(v,m))


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    for k,x in b.items():
        hit=x['q']>0
        assert np.array_equal(x[hit],b['D'][hit])
        clear=hit&~x['over_in']
        both=clear&~x['over_out']
        def sums(mask):
            return [x['net'][mask&h].sum()/100 for h in (x['day']<p.split,x['day']>=p.split)]
        extra[k].update(clear=sums(clear),both_clear=sums(both),unloaded=both.sum())
    return extra


def checks(k,s):
    t=s['base']['extra']
    return dict(**required(k,s),clear=all(a>b for a,b in zip(t[k]['clear'],t['D']['clear'])))


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['paired'])>=20
