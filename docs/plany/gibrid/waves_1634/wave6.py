"""Alternative anchors with fixed cold start, independent of subsequent outcomes."""
import numpy as np
from .first import forecast,levels,examples
from . import pathdata,clockdata


def basis(x,h,j,f):
    a=x['V'][j]
    k,d,p=[np.log(v/a) for v in (x['J'] if h==22 else x['K'],x['V'][23],x['V'][24])]
    Z,_,D,_,B=x['R2'] if 'R2' in x else pathdata.lag(x['s'],False)
    T,_,S=x['CL'] if 'CL' in x else clockdata.lag(x['s'],False)
    u=k-k.mean(1,keepdims=True)
    pos=lambda t:(t>1e-10).astype(int)
    if h==1:
        z=d.mean(1,keepdims=True)+u
        t=(D-np.tanh(1.),T,B,Z,S)[f]
        s=np.where(pos(t),2,pos(z))
    elif h==5:
        z=k+.5*(p-p.mean(1,keepdims=True))
        t=(u,p,k*p,T,Z)[f]
        s=pos(z)+pos(t)
    else:
        z=k+.5*p
        t=(B,D-np.tanh(1.),S,T,Z*T)[f]
        s=pos(z)+pos(t)
    return a,z,s


def design(x,h,j,f):
    a,z,s=basis(x,h,j,f)
    if x['s'][0]<np.datetime64('2015-04-01'):
        a=x['J'] if h==22 else x['K']
    return a,z,s


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=map(np.concatenate,zip(*(examples(a,y,h,j,f,basis) for a,y in hist)))
        c=levels(m,r,z,h,0)
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
