"""One-day damage to an observable prior move."""
from dataclasses import replace
import numpy as np
from .rules224 import GROUPS,PAIRS,MATCH,starts,block,morning,lag,regimes,events,past_window
from .rules224 import detail as previous,FILES as PRIOR,power

FILES=(*PRIOR,'rules224.py')


def loss(y,shock):
    w=past_window(y,6)
    prev=w[:,:,-1]
    good=np.isfinite(w).all(2)&(y<prev)
    up=good&(prev>w[:,:,0])
    a=up&(y*y<prev*w[:,:,0])
    b=up&(y<w[:,:,1:].min(2))
    c=good&(np.diff(w[:,:,2:],axis=2)>0).all(2)&(y<w[:,:,2])
    return a,b,c,good&shock


def strongest(y):
    ok,levels=regimes(y)
    return ok&levels[0]


def build(p,masks,strong):
    n=morning(p)
    p.standard=n.signal
    hit=p.close[:,:,1]<p.close[:,:,0]
    out={}
    for k,m in zip('ABCD',masks):
        use=block(p,starts(p,m)&strong,5)
        signal=(lag(use)==1)&hit
        out[k]=replace(n,signal=signal,accept=signal)
    return out


def rules(p):
    y=p.close[:,:,45]
    return build(p,loss(y,events(p)[0][2]),strongest(y))


def detail(p,b,arr,cfg):
    extra=previous(p,b,arr,cfg)
    for k,x in extra.items():
        rows=b[k]
        mask=(rows['q']>0)&~p.standard[rows['day']+p.first,rows['j']]
        money=np.zeros(arr[k]['net'].shape[1],dtype=np.int64)
        np.add.at(money,rows['j'][mask],rows['net'][mask])
        x.update(remainder=(money.sum()-money.max())/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,novel=min(t['new_net'])>0,residual=t['remainder']>0)
