"""Directed same-morning neighbours in forecast deviations. No return at the forecast origin."""
import numpy as np
from .first import examples,forecast,levels
from .wave2 import shared


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    dist=np.round(abs(v[:,:,None]-v[:,None,:]),8)
    dist[:,np.arange(17),np.arange(17)]=np.inf
    k=(2,4,8,12,16)[f]
    idx=np.argsort(dist,axis=2,kind='stable')[:,:,:k]
    def peer(t):
        return t[np.arange(len(t))[:,None,None],idx]
    if h==1:
        D=peer(d).mean(2)
        z=D+.5*u
        left,right=d-D,D
    elif h==5:
        U=peer(u).mean(2)
        z=p+u-U
        left,right=p-peer(p).mean(2),u-U
    else:
        neighbors=peer(p)
        P=neighbors.mean(2)
        B=abs(neighbors-p[...,None]).mean(2)
        z=p+.5*v+np.where(abs(p)>1e-10,np.sign(p),0.)*B
        left,right=p-P,P
    return a,z,(left>1e-10).astype(int)+(right>1e-10)


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=map(np.concatenate,zip(*(examples(a,y,h,j,f,design) for a,y in hist)))
        c=levels(m,r,z,h,0)
    return forecast(x,h,j,f,c,design),c
