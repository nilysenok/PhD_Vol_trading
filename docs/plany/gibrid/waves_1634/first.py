"""Regime-dependent elasticities, estimated only on matured prior quarters."""
import numpy as np
from .mathq import newton


def design(x,h,j,f):
    base=x['J'] if h==22 else x['K']
    v=np.log(x['V'][j]/base)
    d=np.log(x['V'][23]/base)
    mv=np.broadcast_to(v.mean(1,keepdims=True),v.shape)
    md=np.broadcast_to(d.mean(1,keepdims=True),v.shape)
    peers=x['C'][4]
    if h==1:
        z=(md+(v-mv),md-(v-mv),mv+(d-md),d,md)[f]
        t=(md,v-mv,mv,v,v)[f]
    elif h==5:
        z=v-mv if f==2 else v
        t=(v,mv,v,peers,v*mv)[f]
    else:
        z=v-mv if f==3 else v
        t=(peers,mv,x['C'][0],mv,v*peers)[f]
    return base,z,np.where(t>1e-10,1,np.where(t< -1e-10,0,2))


def levels(m,r,z,h,f,weights=None):
    n=len(m)
    w=np.ones(n) if weights is None else weights
    a=newton(np.zeros(n,dtype=int),r,z,w,1,17.)
    b=newton(m//17,r,z,w,3,17.,a[0])
    c=np.repeat(b,17)
    if not (h==1 and f==4):
        c=newton(m,r,z,w,51,1.,c)
    return np.r_[a,b,c]


def examples(x,y,h,j,f,fun=design):
    a,z,s=fun(x,h,j,f)
    ok=y>0
    return (s*17+np.arange(17))[ok],y[ok]/a[ok],z[ok]


def forecast(x,h,j,f,c,fun=design):
    a,z,s=fun(x,h,j,f)
    return a*np.exp(z*c[4+s*17+np.arange(17)])


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=[np.concatenate(col) for col in zip(*(examples(a,y,h,j,f) for a,y in hist))]
        c=levels(m,r,z,h,f)
    return forecast(x,h,j,f,c),c


def shared(h,f):
    return h==1 and f==4
