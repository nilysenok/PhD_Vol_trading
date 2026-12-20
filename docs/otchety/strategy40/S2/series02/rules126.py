"""One order per name even when both pre-entry signals are present."""
from dataclasses import replace
import numpy as np
from .daily import sources
from .auction import PAIRS,GROUPS,opening
FILES=('auction.py',)


def flags(p):
    z=sources(p)
    u=opening(p)
    y=z['base']&z['own']
    g=u.signal&(p.close[:,:,1]<u.anchor)
    return y,g,u


def rules(p):
    y,g,u=flags(p)
    p.y,p.z=y,g
    e=y|g
    return {k:replace(u,entry=2,signal=e,accept=w)
            for k,w in zip('ABCD',[y&~g,g&~y,y&g,e])}


def detail2(p,b,arr,cfg):
    v=arr['D']['net']
    assert np.array_equal(sum(arr[k]['net'] for k in 'ABC'),v)
    days=[t[p.first:].any(1) for t in (p.y,p.z)]
    y,g=days
    out={}
    for k,m in zip('ABC',[y&~g,g&~y,y&g]):
        legs=[sum(a[h].sum(1)) for a,h in zip(np.split(v,[p.split]),np.split(m,[p.split]))]
        out[k]=dict(dates=m.sum(),half=np.array(legs)/100,net=v[m].sum()/100)
    t=arr['C']['net'].sum(1)
    out['without']=(t.sum()-t.max())/100
    return out
