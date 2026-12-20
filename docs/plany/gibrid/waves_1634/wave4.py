"""Hierarchical fit with a per-quarter gradient budget at the anchor."""
import numpy as np
from .first import examples,forecast,levels
from .pathdata import lag


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    m=v.mean(1,keepdims=True)
    u=v-m
    pos=lambda t:(t>1e-10).astype(int)
    if h==1:
        z=d.mean(1,keepdims=True)+.5*u
        _,_,D,R,B=x['R2'] if 'R2' in x else lag(x['s'],False)
        t=(D-np.tanh(1.),D-np.tanh(.5),D-np.tanh(1.5),D-R,-B)[f]
        s=np.where(pos(t),2,pos(z))
    elif h==5:
        sign=pos(v*p)-pos(-v*p)
        z=p+.5*(u,u*sign,v,m,v-d)[f]
        s=pos(p)+pos(u)
    else:
        z=p+.5*v
        s=pos(z)+pos((p-p.mean(1,keepdims=True),u,v-p,p*u,v*p)[f])
    return a,z,s


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        groups=[]
        for a,y in hist:
            m,r,z=examples(a,y,h,j,f,design)
            cost=abs((r-1)*z).sum()
            w=min(1.,abs(z).sum()/cost) if cost else 1.
            groups.append((m,r,z,np.full(len(m),w)))
        m,r,z,w=map(np.concatenate,zip(*groups))
        c=levels(m,r,z,h,0,w)
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
