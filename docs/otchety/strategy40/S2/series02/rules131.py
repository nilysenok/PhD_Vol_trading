"""A second signal may use only the cash reserved before the first order."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES
from book import execute
from .rules126 import flags
from .auction import PAIRS,GROUPS
from .legs import fund
from rules81 import SECTORS
FILES=('auction.py','rules126.py','legs.py','../rules81.py')


def groups(held):
    out=held.copy()
    for s in SECTORS:
        ids=[NAMES.index(key) for key in s.split()]
        out[:,ids]=held[:,ids].any(1,keepdims=True)
    return out


def rules(p):
    y,z,u=flags(p)
    n=np.isfinite(u.shock).sum(1)
    p.wide=((n>=11)&(3*(u.shock<0).sum(1)>=2*n))[:,None]
    p.y,p.z=y,z
    d=replace(u,signal=y|z,accept=y|z,budget='legs',end=25)
    return dict.fromkeys('ABCD',d)


def trade(p,r,cfg):
    def assemble(funds):
        d=replace(r['D'],budget='past')
        early=execute(p,replace(d,accept=p.y),cfg,funds//2,external=True)
        held=np.zeros_like(p.y)
        held[early['day']+p.first,early['j']]=early['q']>0
        out={}
        tests=[~groups(held),True,~(p.wide&held),True]
        for k,m in zip('ABCD',tests):
            w=np.where(p.wide,.5,1.) if k=='B' else 1.
            u=replace(d,entry=2,end=10,accept=p.z&m,weight=w)
            out[k]=[early,execute(p,u,cfg,funds//2,external=True)]
        return out
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    day=arr['D']['net'].sum(1).argmin()
    info={}
    for k in 'ABCD':
        a,z=p.legs[k]
        yes=a['day']==day
        info[k]=dict(daily=a['net'][yes].sum()/100,gap=z['net'][yes].sum()/100,
                 all=z['net'].sum()/100,changed=(z['q']!=p.legs['D'][1]['q']).sum())
    return info
