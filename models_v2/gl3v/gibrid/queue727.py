"""K730. Observation laws on the joint filtration of target dates."""
from math import erf,log,sqrt
import numpy as np
from scipy.special import logsumexp

LAWS='ELMXWU'
E=7/9
T=1/sqrt(E)
Q=3/sqrt((3+T*T)**2+T*T)
W=log(2)
A=log(4)/3
QL=erf(W/sqrt(2*E))
QX=np.exp(-A)-np.exp(-4*A)
QW=-np.expm1(-6*W/sqrt(13))
QU=max(QL,QX,QW)


def factors(r):
    if (r<=0).any() or not np.isfinite(r).all():
        raise ValueError('zero or absent')
    hit=((r>=.5)&(r<=2)).astype(float)
    smooth=4*(r*np.exp(-r))
    phase=np.cos(T*np.log(r))
    result=np.stack([.5+smooth/2,.5+hit/(2*QL),1+(phase-Q)/2,
                     .5+hit/(2*QX),.5+hit/(2*QW),.5+hit/(2*QU)],axis=-1)
    if not np.isfinite(result).all() or (result<=0).any():
        raise ValueError('capital')
    return np.log(result)


def path(days,indices,changes,n):
    if len(indices)!=len(days) or len(changes)!=len(days):
        raise ValueError('size')
    dates,k=np.unique(days,return_inverse=True)
    if len(set(zip(k,indices)))!=len(indices):
        raise ValueError('repeated outcome')
    values=np.zeros((len(dates),n,len(LAWS)))
    values[k,indices]=changes
    return dates,values,np.cumsum(values,axis=0)


def aggregate(values,history):
    total=logsumexp(history,axis=1)-log(history.shape[1])
    start=np.vstack([np.zeros((1,len(LAWS))),total])
    peak=np.maximum.accumulate(start,axis=0)
    removed=logsumexp(history[-1]-values,axis=1)-log(history.shape[1])
    share=np.exp(history[-1].max(0)-logsumexp(history[-1],axis=0))
    stats=dict(log=total[-1],maximum=peak[-1],drawdown=(peak-start).max(0),
               low=removed.min(0),high=removed.max(0),share=share,positive=(history[-1]>0).sum(0))
    return total,stats
