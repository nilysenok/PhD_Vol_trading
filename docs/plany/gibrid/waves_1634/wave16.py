"""Smooth empirical ranks over the last 22 strictly earlier forecasts of this block."""
import numpy as np
from .first import examples,forecast,levels
from .wave2 import shared


def rank(x):
    x=np.round(x,8)
    n=np.minimum(22,np.arange(len(x)))[:,None]
    window=np.lib.stride_tricks.sliding_window_view(
        np.pad(x,((22,0),(0,0)),constant_values=np.nan),23,axis=0)
    before=window[...,:22]
    return (1.+(before<x[...,None]).sum(2)*2+(before==x[...,None]).sum(2))/(2*n+2)


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    s={1:d.mean(1,keepdims=True),5:p-p.mean(1,keepdims=True),22:np.median(p,1,keepdims=True)}[h]
    r=np.broadcast_to(rank(s),a.shape)
    q=rank(u)
    t=(r,q,(r+q)/2,np.minimum(r,q),np.maximum(r,q))[f]
    idx=(t>1/3+1e-10).astype(int)+(t>2/3+1e-10)
    if h==1:
        z=s*(.5+r)+.5*u
    elif h==5:
        z=p+(.5+q)*u
    else:
        z=p*(.5+r)+.5*v
    return a,z,idx


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=map(np.concatenate,zip(*(examples(a,y,h,j,f,design) for a,y in hist)))
        c=levels(m,r,z,h,0)
    return forecast(x,h,j,f,c,design),c
