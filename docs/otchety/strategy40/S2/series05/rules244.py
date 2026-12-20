"""One order at most. Do not retry with the next name."""
from dataclasses import replace
import numpy as np
from k12dev import past,cap,M
from .rules237 import peers,morning,lag,filtered,compare,GROUPS,PAIRS,MATCH,FILES as PRIOR
from .rules224 import scale,normalized

FILES=(*PRIOR,'rules237.py')


def choose(e,score):
    out=np.zeros_like(e)
    for i in np.flatnonzero(e.any(1)):
        j=np.flatnonzero(e[i])
        v=score[i,j]
        out[i,j[np.argmax(np.where(np.isfinite(v),v,-np.inf))]]=True
    return out


def rules(p):
    n=morning(p)
    g,f=p.close[:,:,0],p.close[:,:,1]
    e=n.signal&(f<g)
    y=p.close[:,:,45]
    r=lag(y,2)/lag(y,22)-1
    a=r-peers(r)
    loss=np.log(f/g)
    s=past(loss,60,120,True)
    b=n.shock/np.where(n.scale>0,n.scale,np.nan)-loss/np.where(s>0,s,np.nan)
    c=-np.minimum(1.e7/M,cap(p,2)*.1)/(p.low[:,:,1]*p.volume[:,:,1])
    p.multi=e.sum(1)>1
    return filtered(replace(n,signal=e,accept=e),[choose(e,v) for v in (a,b,c)])


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    d=b['D']
    contested=p.multi[d['day']+p.first]
    many=arr['D']['q'].astype(bool).sum(1)>1
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        both=yes&many[x['day']]
        assert np.array_equal(x[~contested],d[~contested])
        delta=(arr[k]['net']-arr['D']['net']).sum(1)
        extra[k].update(local=normalized(scale(p,x[contested]),scale(p,d[contested])),
                        races=[(m&both).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                        single=x['net'][~contested].sum()/100,selected=x['net'][contested].sum()/100,
                        trimmed=(delta.sum()-np.sort(delta)[-3:].sum())/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,local=min(t['local'])>0,trim=t['trimmed']>0)


def power(k,s):
    return min(s['extra'][k]['races'])>=10
