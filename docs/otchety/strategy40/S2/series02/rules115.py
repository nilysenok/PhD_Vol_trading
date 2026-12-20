"""Crossed benchmarks are counted after a causal order, never back-filled."""
from dataclasses import replace
import numpy as np
from performance import contrast
from .auction import opening,movement
FILES=('auction.py',)
GROUPS=[tuple('ABCDT')]
PAIRS=[('A','D',0.),('B','T',0.),('C','T',0.)]


def rules(p):
    d=opening(p)
    g,f=d.anchor,p.close[:,:,1]
    q=np.sqrt(d.reference*g)
    a=q*(1-.0012)*(1-.0005)>g*(1+.0012)*(1+.0005)
    t=replace(d,entry=2)
    return dict(A=replace(d,accept=d.signal&a),B=replace(t,accept=d.signal&(f<q)),
                C=replace(t,accept=d.signal&(f<g)),D=d,T=t)


def detail2(p,b,arr,cfg):
    info=movement(p,b,arr,cfg)
    for k,v in b.items():
        a=v[v['q']>0]
        i,j=a['day']+p.first,a['j']
        q=np.sqrt(p.close[i-1,j,51]*p.close[i,j,0])
        cross=a['o']>=q
        info[k].update(cross=cross.sum(),edge=a['net'][cross].sum()/100)
    info['C_B']=contrast(p,arr['C'],arr['B'],cfg,0,False)
    return info
