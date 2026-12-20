"""One yesterday price is known to all four time windows."""
from dataclasses import replace
import numpy as np
from book import shock
from .auction import PAIRS,GROUPS,opening,movement
FILES=('auction.py',)


def rules(p):
    u=opening(p)
    g=u.anchor
    m=p.close[:,:,9]
    d=u.signal&(p.close[:,:,1]<g)
    events=[(~u.signal)&(u.scale>0)&np.isfinite(g),u.signal&(m>g),d,d]
    out={}
    for k,t,e in zip('ABCD',[10,19,37,2],events):
        y=p.close[:,:,t-1]
        x,s,w=shock(u.reference,y)
        if k=='A':
            e &= w
        if k in 'BC':
            e=e&(y<g)&(s>0)
        out[k]=replace(u,entry=t,end=t+8,signal=e,accept=e)
    return out


def detail2(p,b,arr,cfg):
    info=movement(p,b,arr,cfg)
    x,y=arr['C'],arr['D']
    amount=np.minimum(x['debit'],y['debit'])
    t=[v['net']*amount/v['debit'].clip(min=1) for v in (x,y)]
    info['balanced']=[v.sum()/100 for v in np.split(t[0]-t[1],[p.split])]
    info['matched']=[v['net'][amount>0].sum()/100 for v in (x,y)]
    return info
