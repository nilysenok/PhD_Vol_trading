"""К629. Conditional graph contrasts and reciprocal QLIKE correction."""
from math import fsum
import numpy as np
from .net624 import (PARENTS,CHANNELS,states,signals,graph,admissible,train,OTHER,IDS,summary)

MODELS = tuple(a+k for a in CHANNELS for k in 'RCEK')
RULES = PARENTS+MODELS
PAIRS = [(k+'R','XP') for k in CHANNELS]


def project(y,q):
    for _ in range(2):
        for v in q:
            y = y-v*np.sum(y*v,axis=-1,keepdims=True)
    return y


def basis(cols):
    result = []
    for orig in cols:
        residue = project(orig,result)
        length = np.linalg.norm(residue)
        if length>1.e-10*max(1.,np.linalg.norm(orig)):
            result.append(residue/length)
    return result


def design(features,base):
    out = np.zeros((*features.shape[:2],12))
    rank = np.zeros(len(features),dtype=int)
    zero = np.ones((len(features),12),dtype=int)
    for t in np.flatnonzero(features[:,0,0]):
        frame = features[t]
        b = np.log(base['T'][t]/base['XP'][t])
        q = basis([np.ones(17),b,frame[:,1],frame[:,2],frame[:,5]])
        rank[t] = len(q)
        idx = [6+3*i+j for i in range(3) for j in (0,1,2,0)]
        a = frame[:,idx].T
        a -= a.mean(axis=1,keepdims=True)
        length = np.linalg.norm(a,axis=1,keepdims=True)
        zero[t] = (length<=1.e-12).ravel()
        a = np.divide(a,length,out=np.zeros_like(a),where=length>1.e-12)
        z = project(a,q)
        if any(np.max(abs(np.sum(z*v,axis=1)))>1.e-11 for v in q):
            raise ArithmeticError('projection')
        z[3::4] = a[3::4]
        out[t] = z.T
    energy = (out**2).sum(axis=1)
    if not ((energy>=0.)&(energy<=1.+1.e-12)).all():
        raise ValueError('norm')
    return np.concatenate([features[:,:,:1],out],axis=2),rank,zero,energy


def estimate(x,r,w,v):
    a = w*x
    def grad(b):
        return np.sum(a*(r-1./(1.+b*x)))+22.*b
    lo,hi = -.5,.5
    if grad(lo)>=0.:
        b = lo
    elif grad(hi)<=0.:
        b = hi
    else:
        for i in range(60):
            b = .5*(lo+hi)
            u = grad(b)
            if u==0.:
                break
            if u>0.:
                hi = b
            else:
                lo = b
    u = grad(b)
    err = max(0.,-u) if b==-.5 else max(0.,u) if b==.5 else abs(u)
    if not err<=1.e-9:
        raise ArithmeticError('KKT')
    dates,index = np.unique(v,return_inverse=True)
    contributions = np.bincount(index.ravel(),weights=a*(1.-r))
    if not len(dates):
        return b,err,0.,0.,0.,0
    total = contributions.sum()
    low,high = contributions.min(),contributions.max()
    actual = fsum(contributions)
    stable = ((actual>1.e-10 and fsum(np.delete(contributions,contributions.argmax()))>1.e-10)
              or (actual< -1.e-10 and fsum(np.delete(contributions,contributions.argmin()))< -1.e-10))
    return b,err,total,low,high,int(stable)


def apply(archive,cut,x,base):
    pred = dict(base)
    params = []
    n,last = 0,''
    if archive:
        s,v,j,raw,r,w = [np.concatenate(t) for t in zip(*archive)]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
    for i,k in enumerate(MODELS,start=1):
        stats = estimate(raw[:,i],r,w,v) if n>=22 else (0.,0.,0.,0.,0.,0)
        b,err,total,low,high,stable = stats
        pred[k] = base['XP']/(1.+b*x[:,:,i])
        params.append(dict(rule=k,active_days=n,last=last,beta=b,gradient=err,
                           total=total,low=low,high=high,stable=stable))
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('prediction')
    return pred,params
