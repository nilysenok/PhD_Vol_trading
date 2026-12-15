"""K695. Learn carry from the most recent settled vintage."""
import numpy as np
from . import queue687 as prev,queue691 as hist
from .queue688 import CHANNELS,PARENTS,records,split,solve
from .queue689 import MODELS,controls


def archive(panel,names,s,xp,cut):
    vt,rv=prev.calendar(panel,names,s,cut,True)
    v,idx,_=hist.match(s,vt)
    return v,hist.aligned(idx,rv,xp),vt,rv


def feature_rows(v,raw,days):
    rank=np.searchsorted(v,days,side='left')
    padded=np.concatenate([np.zeros((2,17,4)),raw])
    def at(j):
        a,b,c,y=padded[j].transpose(2,0,1)
        scale=np.where(c>0.,c,1.)
        return (b-c)/scale,(a-b)/scale,(y-a)/scale,y/scale-(c>0.)
    return (at(rank+1),at(rank)),rank


def design(d):
    def g(x):
        return x/(1.+abs(x))
    def stack(*coords):
        return np.stack((one,*coords),axis=-1)
    def vector(v):
        l,n,e,r=v
        a,b=g(r),g(hist.peer(r))
        z=dict(S=g(hist.peer(e)),V=-g(l)*g(n),A=g(e-hist.peer(l+n)))
        control=dict(S=g(e),V=abs(z['V']),A=g(e-(l+n)))
        return a,b,z,control
    zero=np.zeros_like(d[0][0])
    one=np.ones_like(zero)
    x,y,z,c=vector(d[0])
    x0,y0,z0,_=vector(d[1])
    out={'U':stack(x,y,zero),'K':stack(zero,zero,zero),'J':stack(zero,zero,c['S'])}
    for k in CHANNELS:
        out[k+'R']=out[k+'G']=out[k+'D']=stack(x,y,z[k])
        out[k+'L']=stack(x,y,c[k])
        out[k+'E']=stack(x0,y0,z0[k])
        out[k+'C']=stack(zero,zero,z[k])
    return out


def fit(w,r):
    n=len(r)
    if not n:
        return {k:(np.zeros((17,3,4)),np.zeros((3,4)),0.) for k in MODELS}
    if not np.isfinite(r).all() or (r<0).any():
        raise ValueError('input')
    fits={}
    for name in MODELS:
        a=w[name]
        lhs=np.zeros((204,204))
        ii=np.arange(51)
        gram=np.einsum('sij,sik->ijk',a,a,optimize=False)/17.
        lhs.reshape(51,4,51,4)[ii,:,ii,:]=np.repeat(gram,3,axis=0)
        rhs=np.einsum('sij,sih->ihj',a,r-1.,optimize=False).reshape(-1)/17.
        fits[name]=solve(lhs,rhs,name[-1] if len(name)>1 else 'R')
    return fits


def factors(w,fits):
    out={}
    for k in MODELS:
        raw=1.+np.einsum('sij,ihj->sih',w[k],fits[k][0],optimize=False)
        if not np.isfinite(raw).all():
            raise ValueError('factor')
        out[k]=(np.clip(raw,.5,2.),(raw<.5)|(raw>2.))
    return out


def check_distances(key,w,fits,out):
    if not len(w['U']):
        return
    a=factors(w,fits)
    for k in CHANNELS:
        for j in controls(k):
            dist=abs(a[k+'R'][0]-a[j][0]).max()
            if min(abs(fits[k+'R'][0]-fits[j][0]).max(),dist)<=1.e-12:
                raise ValueError('indistinguishable')
            out['distance'].append(dict(**key,channel=k,control=j,maximum=dist))


def forecast(xp,w,fits):
    out={}
    for key,(a,cap) in factors(w,fits).items():
        result=xp*a
        if (result<=0).any() or not np.isfinite(result).all():
            raise ArithmeticError('price')
        out[key]=(result,cap)
    return out
