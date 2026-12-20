"""One-sided rescheduling of an evening entry and the next morning sale."""
from dataclasses import replace
import numpy as np
from k12dev import cap,M
from .rules161 import recovery,PAIRS,FILES as HISTORY
from .night import info,scaled,normal
FILES=(*HISTORY,'rules161.py')
GROUPS=[tuple('ABCDTU')]


def constrained(buy,sell):
    def poor(v):
        return ~(v*.1>=1.e7/M)
    a=np.lib.stride_tricks.sliding_window_view(poor(buy[:-2]),20,axis=0)
    b=np.lib.stride_tricks.sliding_window_view(poor(sell[1:-1]),20,axis=0)
    out=np.ones_like(buy,float)
    out[21:]=np.where((a.sum(2)>=5)&(b.sum(2)>=5),.5,1.)
    return out


def rules(p):
    d=recovery(p)
    p.hold=d.signal
    v=lambda t:p.low[:,:,t]*p.volume[:,:,t]
    good=v(1)>=cap(p,1)/2
    b=replace(d,exit='morning',anchor=np.where(np.roll(good,-1,axis=0),8,2))
    t=replace(d,entry=47)
    return dict(A=replace(t,exit='shares'),B=b,C=replace(d,weight=constrained(v(46),v(8))),
                D=d,T=t,U=replace(b,anchor=np.full_like(d.shock,10)))


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        changed=(x['q']!=y['q'])|(x['sell']!=y['sell'])|(x['buy']!=y['buy'])
        extra[k]=dict(**info(p,x),equal=scaled(x,y,p.split),
                      gain=(x['net']-y['net'])[changed].sum()/100,
                      changes=[((x['q']!=b['T']['q'])&m).sum() for m in (x['day']<p.split,x['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']['arms']
    return dict(**normal(k,s),pressure=k!='C' or t[k]['over_sell']<t['D']['over_sell'],
                stressful=min(s['joint']['arms'][k]['halves'])>0)


def power(k,s):
    return k!='A' or min(s['extra'][k]['changes'])>=10
