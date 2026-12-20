"""One adverse observation under an actual, separately funded position."""
from dataclasses import replace
import numpy as np
from k12dev import M,past
from book import execute,matrices
from rules60 import combine
from .rules98 import rules as original
from performance import contrast
FILES=('rules98.py','../rules60.py')
GROUPS=[tuple('ABCD')]
PAIRS=[('A','D',0.),('B','A',0.),('C','A',0.)]


def rules(p):
    d=original(p)['C']
    x=np.log(p.close[:,:,11]/p.open[:,:,1])
    s=past(x,60,120,mad=True)
    repeat=(s>0)&(x < -s)
    a=replace(d,anchor=repeat.astype(float))
    return dict(A=a,B=replace(a,exit='defer',end=43),C=replace(a,budget='split'),D=d)


def trade(p,r,cfg):
    cap=np.full((len(p.days),M),cfg.reserve)
    funds=cap.copy()
    for _ in range(len(cap)+1):
        a,b=[execute(p,r[k],cfg,funds//2) for k in 'AB']
        entered=np.zeros_like(r['A'].signal)
        entered[a['day']+p.first,a['j']]=a['q']>0
        second=replace(r['A'],entry=13,accept=entered&(r['A'].anchor==1))
        v=execute(p,second,cfg,funds//2)
        books=dict(A=a,B=b,C=combine(p,a,v,cfg),D=execute(p,r['D'],cfg,funds))
        new=cap.copy()
        for book in books.values():
            new[1:]=np.minimum(new[1:],cfg.reserve+matrices(p,book,cfg)['net'].cumsum(0)[:-1])
        if np.array_equal(new,funds):
            p.added=v
            return books,(a,v)
        funds=new
    raise RuntimeError('no causal convergence')


def detail2(p,b,arr,cfg):
    out={}
    for k in 'BC':
        mask=b[k]['sell']!=b['A']['sell'] if k=='B' else p.added['q']>0
        d=np.unique(b[k]['day'][mask])
        out[k]=dict(dates=[(d<p.split).sum(),(d>=p.split).sum()],n=mask.sum(),
                    against=contrast(p,arr[k],arr['D'],cfg,0,False)['halves'])
    out['added']=p.added['net'].sum()/100
    return out
