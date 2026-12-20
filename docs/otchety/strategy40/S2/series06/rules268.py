"""One previous-session scale for all times versus the same clock interval."""
import numpy as np
from k12dev import past
from book import charge,price
from series05.rules230 import strongest,FILES as OLD
from .rules267 import (moves,history,choose,detail as prior,checks,power,MATCH,VARIABLE,
                       PAIRS,GROUPS,SLOTS,FILES as PREV)
FILES=(*PREV,'rules267.py','../series05/rules230.py',
       *('../series05/'+x if '/' not in x else x for x in OLD))


def pooled(z):
    all_times=z.transpose(0,2,1).reshape(-1,z.shape[1])
    return tuple(past(all_times,60,120,m)[::12,:,None] for m in (False,True))


def conditions(p):
    z=moves(p)
    m,s=history(z)
    center,disp=pooled(z)
    prior=(moves(p,SLOTS-3)+moves(p,SLOTS-6))/2
    valid=strongest(p.close[:,:,45])[:,:,None]&(s>0)&(disp>0)&np.isfinite(prior)&(z<0)
    a=valid&(z<m-3*s)
    b=valid&(z<prior-3*disp)
    return z,s,np.broadcast_to(disp,z.shape),[a,b,a&b,valid&(z<center-3*disp)]


def rules(p):
    z,s,u,masks=conditions(p)
    p.entries={}
    return {k:choose(p,k,z,v,b) for k,v,b in zip('ABCD',(s,u,s,u),masks)}


def timing(x,y,cfg):
    original={(v['day'],v['j']):v for v in y if v['q']}
    shifted=cost=volume=unmatched=0
    for v in x[x['q']>0]:
        r=original.pop((v['day'],v['j']),None)
        if r is None:
            unmatched+=int(v['net'])
            continue
        assert r['sell']==v['sell'] and r['x']==v['x']
        shifted+=int(r['buy']!=v['buy'])
        q=int(min(r['q'],v['q']))
        change=sum(charge(q,price(r['o'],cfg.bp)))-sum(charge(q,price(v['o'],cfg.bp)))
        cost+=change
        volume+=int(v['net']-r['net'])-change
    unmatched-=sum(int(v['net']) for v in original.values())
    assert cost+volume+unmatched==x['net'].sum()-y['net'].sum()
    return dict(switched=shifted,quote=cost/100,size=volume/100,other=unmatched/100)


def detail(p,b,arr,cfg):
    extra=prior(p,b,arr,cfg)
    for k in 'ABC':
        extra[k].update(timing(b[k],b['D'],cfg))
    return extra
