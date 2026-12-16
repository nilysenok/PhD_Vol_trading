"""K806. Frozen quarterly estimates relative to the geometric reference."""
import numpy as np
from . import queue746 as old

RULES='ICTPEK'


def support(history,cut,names):
    state=old.support(history,cut)
    rows=[]
    for j,name in enumerate(names):
        if history:
            s,v,i,z=map(np.concatenate,zip(*history))
            own=i==j
            n=int(own.sum())
            k=int((own&(z>2)).sum())
            days=len(np.unique(v[~own]))
            tail=len(np.unique(v[~own&(z>2)]))
        else:
            n=k=days=tail=0
        ready=int(n>=22 and days>=22 and tail>=2)
        rows.append(dict(ticker=name,n=n,k=k,peer_days=days,tail_days=tail,ready=ready))
    count=sum(a['ready'] for a in rows)
    many=sum(a['ready'] for a in rows if a['k']>0)
    active=state['days']>=22 and state['names']==17 and many>=9
    state.update(ready=count,tail=many,active=int(active))
    return state,rows


def smooth(x,decay):
    w=np.exp2(-np.arange(len(x)-1,-1,-1)/22) if decay else np.ones(len(x))
    return (22+(x*w).sum())/(22+w.sum())


def daily(x,v):
    dates,ix,count=np.unique(v,return_inverse=True,return_counts=True)
    return np.bincount(ix,weights=x)/count


def ratios(history,cut,enabled):
    old.support(history,cut)
    result=np.ones((17,6))
    if np.any(enabled):
        s,v,i,z=map(np.concatenate,zip(*history))
        assert np.isfinite(z).all() and (z>0).all()
        for j in np.flatnonzero(enabled):
            own=i==j
            peer=daily(z[~own],v[~own])
            local=daily(z[own],v[own])
            assert len(local)==own.sum()
            excess=z[(~own)&(z>2)]-2
            k=int((own&(z>2)).sum())
            I=smooth(local,False)
            K=smooth(np.minimum(local,2),False)
            T=K+k*excess.mean()/(22+len(local))
            assert abs(K+np.maximum(local-2,0).sum()/(22+len(local))-I)<1.e-11*max(1,I)
            result[j]=I,smooth(peer,True),T,smooth(local,True),smooth(peer,False),K
    return result


def generate(B,X,m,enabled):
    M=np.maximum(B,X)
    lo=np.minimum(B,X)
    tau=.5/M
    nu=np.sqrt(B*X)*m
    below=enabled&(nu<lo)
    above=enabled&(nu>M)
    inside=enabled&~(below|above)
    def opt(f):
        return np.clip((f-nu)/(nu*f),-tau,tau)
    free=np.where(enabled,opt(X),0.)
    restrict=(X-B)*free<0
    d=np.where(restrict,0.,free)
    robust=np.where(below,opt(lo),np.where(above,opt(M),0.))
    counts=np.stack([a.sum(0) for a in (below,inside,above,restrict)],axis=1)
    assert np.array_equal(counts[:,:3].sum(1),len(X)*enabled)
    return (robust,free,d),counts
