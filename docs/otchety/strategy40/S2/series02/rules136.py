"""One funding ceiling with distinct controls for each signal source."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from book import execute
from .rules126 import flags
from .auction import PAIRS,GROUPS
from .legs import fund
FILES=('auction.py','rules126.py','legs.py')


def rules(p):
    y,z,u=flags(p)
    p.first_y,p.first_z=y,z
    p.liquid=np.nan_to_num(np.minimum(1,cap(p,25)/cap(p,2)))
    d=replace(u,entry=2,signal=y|z,accept=y|z,budget='legs',end=25,anchor=p.close[:,:,1])
    return dict.fromkeys('ABCD',d)


def trade(p,r,cfg):
    y,z=p.first_y,p.first_z
    d=replace(r['D'],budget='past')
    def assemble(funds):
        leg=lambda t,f:execute(p,t,cfg,f,external=True)
        a=replace(d,accept=y&~z)
        v=replace(d,accept=z,end=10)
        ordinary=leg(a,funds)
        quick=leg(v,funds)
        other=np.where((y&z)[p.first:],funds//2,funds)
        return dict(A=[ordinary,leg(replace(v,exit='once'),funds)],
                    B=[leg(replace(a,weight=p.liquid),funds),quick],
                    C=[ordinary,leg(v,other),leg(replace(a,entry=3,accept=y&z),funds//2)],
                    D=[ordinary,quick])
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    info={}
    for k in 'ABCD':
        info[k]=[dict(fills=(v['q']>0).sum(),cost=v['debit'].sum()/100,net=v['net'].sum()/100)
                 for v in p.legs[k]]
    info['missed']=b['D']['net'][(b['A']['q']==0)&(b['D']['q']>0)].sum()/100
    return info
