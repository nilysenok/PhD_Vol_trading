"""Time budget, fixed subaccounts or conditional transfer of a cash envelope."""
import numpy as np
from book import matrices
from .rules126 import flags
from .rules128 import trade,allocate
from .auction import PAIRS,GROUPS
FILES=('auction.py','rules126.py','legs.py','rules128.py')


def rules(p):
    y,g,u=flags(p)
    p.both=y&g
    return allocate(y,g,u,dict(A=(.5*y,.5*g),B=(1.*y,1.*(g&~y)),
                              C=((8/23)*(y&~g),1.*g),D=(1.*(y&~g),1.*g)))


def detail2(p,b,arr,cfg):
    info={}
    ref=b['D']
    same=p.both[ref['day']+p.first,ref['j']]
    assert np.array_equal(b['B'][~same],ref[~same])
    for k in 'ABCD':
        v=(arr['D']['exp']-arr[k]['exp']).mean(1)
        legs=[]
        for t in p.legs[k]:
            legs.append(dict(turn=(t['debit']+t['credit']).sum()/100,net=t['net'].sum()/100,
                             usage=matrices(p,t,cfg)['exp'].mean()*100))
        info[k]=dict(legs=legs,free=(v*p.rf).sum()*cfg.capital)
    return info
