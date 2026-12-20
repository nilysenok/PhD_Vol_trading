"""Freshness and capacity of a frozen lower auction and lower close list."""
from dataclasses import replace
import numpy as np
from book import execute,matrices
from k12dev import M
from .rules115 import rules as prior
from .auction import PAIRS,GROUPS
from rules60 import combine

FILES=('auction.py','rules115.py','../rules60.py')


def rules(p):
    u=prior(p)['C']
    b=replace(u,signal=u.accept)
    return dict(A=replace(b,budget='auction'),B=b,C=replace(b,budget='split'),
                D=replace(b,budget='unlimited'))


def trade(p,r,cfg):
    cap=np.full((len(p.days),M),cfg.reserve)
    funds=cap.copy()
    for _ in range(len(cap)+1):
        b={k:execute(p,r[k],cfg,funds) for k in 'ABD'}
        a=execute(p,r['A'],cfg,funds//2)
        v=execute(p,replace(r['B'],entry=3,budget='current'),cfg,funds//2)
        b['C']=combine(p,a,v,cfg)
        new=cap.copy()
        for book in b.values():
            new[1:]=np.minimum(new[1:],cfg.reserve+matrices(p,book,cfg)['net'].cumsum(0)[:-1])
        if np.array_equal(new,funds):
            p.parts=(a,v)
            return b,p.parts
        funds=new
    raise RuntimeError('no causal convergence')


def detail2(p,b,arr,cfg):
    return [dict(fills=(v['q']>0).sum(),cost=v['debit'].sum()/100,gross=v['gross'].sum()/100,
                 fee=v['fee'].sum()/100,net=v['net'].sum()/100) for v in p.parts]
