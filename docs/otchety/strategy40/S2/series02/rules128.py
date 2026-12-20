"""One limit, long and short holding windows, both long-only."""
from dataclasses import replace
import numpy as np
from book import execute
from .rules126 import flags
from .auction import PAIRS,GROUPS
from .legs import fund
FILES=('auction.py','rules126.py','legs.py')


def allocate(y,g,u,w):
    e=y|g
    return {k:replace(u,entry=2,end=25,budget='legs',anchor=b,weight=a,signal=e,accept=e)
            for k,(a,b) in w.items()}


def rules(p):
    y,g,u=flags(p)
    h=(y&g).astype(float)
    p.both=y&g
    return allocate(y,g,u,dict(A=(.5*(y+h),.5*(g-h)),B=(.5*(y-h),.5*(g+h)),
                                C=(.5*y+.25*h,.5*g-.25*h),D=(.5*y,.5*g)))


def trade(p,r,cfg):
    def assemble(funds):
        out={}
        for k,t in r.items():
            legs=[]
            for w,end in [(t.weight,25),(t.anchor,10)]:
                leg=replace(t,accept=t.signal&(w>0),budget='past',weight=w,end=end)
                legs.append(execute(p,leg,cfg,funds-4,external=True))
            out[k]=legs
        return out
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    out={}
    base=b['D']
    same=p.both[base['day']+p.first,base['j']]
    for k in 'ABC':
        v=b[k]
        assert np.array_equal(v[~same],base[~same])
        out[k]={t:(v[t][same]-base[t][same]).sum()/100 for t in ('fee','debit','credit','gross','net')}
        out[k]['qty']=(v['q']!=base['q']).sum()
    return out
