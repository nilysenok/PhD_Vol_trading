"""Intraday change of peer concordance, in chronological order without the morning lag."""
import numpy as np


def moving(x):
    means=np.full_like(x,np.nan)
    for i in np.ndindex(x.shape[1:]):
        k=(slice(None),*i)
        a=x[k]
        seen=np.flatnonzero(np.isfinite(a))
        if len(seen)>=22:
            t=np.searchsorted(seen,np.arange(len(a)))
            v=np.lib.stride_tricks.sliding_window_view(a[seen],22).mean(-1)
            means[k][t>=22]=v[t[t>=22]-22]
    return means


def cross(r):
    n=np.isfinite(r).sum(2)
    a=np.nan_to_num(r)
    e=(a*a).sum(2)
    b=a.sum(2)**2-e
    count=np.where(n>=8,n,np.nan)
    return np.stack((e/count,b/(count*(count-1))))


def change(x,b):
    num=x.reshape(2,len(b),2,25)
    valid=np.isfinite(num[0]).all(1)&(np.isfinite(b)&(b>0)).reshape(-1,2,25).all(1)
    E,C=np.where(valid[:,None,:],num/b.reshape(-1,2,25),0.).sum(-1)
    ok=(valid.sum(-1)>=10)&(E>0).all(-1)
    out=np.full(len(b),np.nan)
    out[ok]=.5*np.diff(C[ok]/E[ok],axis=1).ravel()
    return out


def compute(R):
    assert R.shape[1:]==(50,17)
    signals=[]
    for i in range(17):
        r=np.delete(R,i,2)
        x=cross(r)
        b=moving(x[0])
        b[b<=0]=np.nan
        paired=np.where(np.isfinite(np.roll(r,25,axis=1)),r,np.nan)
        signals.append([change(x,b),change(x,np.where(np.isfinite(b),1.,np.nan)),change(cross(paired),b)])
    raw=np.stack(signals,axis=-1).transpose(1,0,2)
    out=np.nan_to_num(raw-moving(raw))
    assert np.abs(out).max()<=2.
    return out.transpose(1,0,2)
