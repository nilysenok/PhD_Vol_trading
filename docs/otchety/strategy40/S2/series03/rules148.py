"""One threshold fixed before the day, three check times."""
from dataclasses import replace
import numpy as np
from k12dev import past
from series02.daily import lag
from .night import events,starts,order,different,normal,scaled
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    z,s,_=events(p)[0]
    prev=lag(p.close[:,:,45])
    b=np.minimum(0,past(z,60,120)-2*s)
    x,y=[np.log(p.close[:,:,k]/prev) for k in [39,42]]
    e=starts(p,(x<b)&(s>0))
    d=replace(order(p,x,s,e,39),exit='morning',anchor=np.zeros_like(z),entry=46)
    return dict(A=replace(d,entry=40),B=replace(d,accept=e&(z<b)),
                C=replace(d,accept=e&(y<b)&(z<b)),D=d)


def detail2(p,b,arr,cfg):
    extra=different(p,b,arr,cfg)
    x,y=b['A'],b['D']
    amount=np.minimum(x['debit'],y['debit'])
    both=amount>0
    assert np.array_equal(x['x'][both],y['x'][both])
    cash=amount*(x['net']/x['debit'].clip(min=1)-y['net']/y['debit'].clip(min=1))
    extra['A']['equal']=[cash[x['day']<p.split].sum()/100,cash[x['day']>=p.split].sum()/100]
    for k in 'BC':
        m=b[k]['q']>0
        assert np.array_equal(y[m],b[k][m])
    extra['C']['against']=scaled(b['C'],b['B'],p.split)
    extra['C']['changes']=[h.sum() for h in np.split(arr['B']['q']!=arr['C']['q'],[p.split])]
    return extra


def checks(k,s):
    t=normal(k,s)
    if k=='C':
        t['twice']=min(s['base']['extra'][k]['against'])>0
    return t


def power(k,s):
    return k!='C' or min(s['extra'][k]['changes'])>=10
