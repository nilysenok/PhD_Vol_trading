"""K686. Local memory, interactions and changing exposures."""
from functools import lru_cache
import numpy as np
from .screen591 import source
from . import queue681 as prior
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


@lru_cache(maxsize=2)
def panel_data(end):
    panel=source(end)
    axis,_,q,has=prior.matrix(panel)
    return panel,axis,(q,has)


def personal(q):
    d=np.full((len(q)+1,17),np.nan)
    z=d.copy()
    if len(q)>=22:
        d[22:]=np.lib.stride_tricks.sliding_window_view(q,22,axis=0).mean(-1)
        z[22:]=(q[21:]-d[22:])/(q[21:]+d[22:])
    return d,z


def solve(H,b):
    A=H+22.*np.eye(len(b))
    result=np.linalg.solve(A,b)
    if abs(A@result-b).max()>1.e-9*(1.+abs(b).max()):
        raise ArithmeticError('normal equations')
    return result


def estimate(training,cols,pooled):
    gram=[]
    rhs=[]
    for _,data,y in training:
        a=data[:,cols]
        a=a-a.mean(0)
        gram.append(a.T@a)
        rhs.append(a.T@(y-y.mean()))
    common=solve(np.mean(gram,axis=0),np.mean(rhs,axis=0))
    slopes=np.array([solve(h,b+22.*common if pooled else b) for h,b in zip(gram,rhs)])
    return common,slopes


def integrate(x,d,xnew):
    m=d[:,0]
    w=1.-abs(xnew[:,None,:]-x).sum(-1)/3.+22./len(m)
    mu=(w*m).sum(1)/w.sum(1)
    tau=(w*d[:,1]).sum(1)/w.sum(1)
    fixed=np.maximum(mu[:,None]*m/m.mean()-1.,0.).mean(1)
    for r in (tau,fixed):
        if (r<np.maximum(mu-1.,0.)-1.e-12*(1.+mu)).any() or (r>mu+1.e-12*(1.+mu)).any():
            raise ArithmeticError('shape')
    return mu,tau,fixed


def peers(z):
    ids=np.arange(17)
    aux=z[:,np.stack([ids[ids!=i] for i in ids])]
    count=np.isfinite(aux).sum(2)
    return np.where(count>=8,np.nansum(aux,axis=2)/np.maximum(count,1),np.nan)


def augment(d,p,means,r):
    l,u,a=(d-means).T
    return np.column_stack((d,p,d[:,2]-p,a*u,a*l,r*l,r*u,r*a))


DESIGNS=([0,1,2,3],[0,1,2,4],[0,1,2,5],[0,1,2,6],[0,1,2,7,8,9],[2])


def coefficients(rows,enhanced):
    return [estimate(enhanced,c,True) for c in DESIGNS]+[estimate(rows,[0,1,2],True)]


def values(x,z,p,history,expanded,coefs,i):
    previous,d,y=history
    mu,tau,fixed=integrate(previous,d,x)
    mean=d.mean(0)
    ex=expanded.mean(0)
    now=np.column_stack([mu,tau,z])
    alt=np.column_stack([mu,fixed,z])
    feature=augment(now,p,mean,1.)-ex
    without=augment(alt,p,mean,1.)-ex
    reversed_time=augment(now,p,mean,-1.)-ex
    def impact(f,b):
        return (f*b).sum(1)/y.mean()
    C=impact(now-mean,coefs[6][1][i])
    E=impact(feature[:,[2]],coefs[5][1][i])
    answer=np.empty((len(x),3,6))
    for k,j in enumerate((0,2,4)):
        cols=DESIGNS[j]
        common,slopes=coefs[j]
        b=slopes[i]
        R=impact(feature[:,cols],b)
        G=impact(feature[:,cols],common)
        U=impact(without[:,cols],b)
        if k==2:
            L=impact(reversed_time[:,cols],b)
        else:
            L=impact(feature[:,DESIGNS[j+1]],coefs[j+1][1][i])
        load=b[1]
        if k==1:
            load=load+(z-mean[2])*b[3]
        if k==2:
            load=load+b[4]
        np.testing.assert_allclose(R-U,load*(tau-fixed)/y.mean(),rtol=0.,atol=1.e-9)
        answer[:,k]=np.column_stack([R,L,E,G,U,C])
    return answer


def raw_features(q,has,start,ask,h):
    if start>ask[0] or ask[-1]>len(q):
        raise ValueError('cut')
    x,a=prior.states(q)
    d,z=personal(q)
    m,v=prior.outcomes(q[:start],has[:start],a[:start],h)
    p=peers(z)
    enhanced=[]
    rows=[]
    records=[]
    ok=True
    for i in range(17):
        t=np.flatnonzero(np.isfinite(m[:,i])&np.isfinite(d[:start,i]))
        end=v[t,i]
        if (end<=t).any() or (end>=start).any():
            raise ValueError('maturity')
        t=t[np.isfinite(q[end,i])]
        Y=q[v[t,i],i]/d[t,i]
        xt=x[t,i]
        market=m[t,i]
        data=np.column_stack((market,np.maximum(market-1.,0.),z[t,i]))
        n=len(t)
        high=int((market>1.).sum())
        ok &= n>=22 and 0<high<n and np.ptp(xt,axis=0).min()>1.e-12 and np.ptp(z[t,i])>1.e-12
        rows.append((xt,data,Y))
        r=2.*np.arange(n)/max(n-1,1)-1.
        if n:
            plus=augment(data,p[t,i],data.mean(0),r)
            enhanced.append((xt,plus,Y))
        means=data.mean(0) if n else np.zeros(3)
        records.append(dict(n=n,high=high,M=means[0],W=means[1],z=means[2],Y=Y.mean() if n else 0.,
                       Sp=0.,Vu=0.,Al=0.,Au=0.,Aa=0.,ready=0))
    out=np.zeros((len(ask),17,62))
    if not ok:
        return out,records,0
    fits=coefficients(rows,enhanced)
    for i,r in enumerate(records):
        r.update(Sp=fits[0][1][i,3],Vu=fits[2][1][i,3])
        r.update(dict(zip(('Al','Au','Aa'),fits[4][1][i,3:])))
        use=np.isfinite(z[ask,i])&np.isfinite(x[ask,i,0])
        r['ready']=int(use.sum())
        result=values(x[ask[use],i],z[ask[use],i],p[ask[use],i],rows[i],enhanced[i][1],fits,i)
        for k in range(3):
            offset=26+k*12
            out[use,i,offset:offset+6]=result[:,k]
            out[use,i,offset+6:offset+12]=1.
    if not np.isfinite(out).all() or not all(np.isfinite(list(r.values())).all() for r in records):
        raise ValueError('nonfinite')
    return out,records,1


def extract(axis,raw,names,days,cut,h):
    start=axis.searchsorted(cut)
    ask=axis.searchsorted(days)
    if start<1 or days[0]<cut or not np.array_equal(axis[ask],days):
        raise ValueError('time')
    q,has=raw
    stop=ask[-1]
    result,records,ok=raw_features(q[:stop],has[:stop],start,ask,h)
    for loc in (0,-1):
        a=ask[loc]
        old,earlier,flag=raw_features(q[:a].copy(),has[:a].copy(),start,np.array([a]),h)
        np.testing.assert_array_equal(result[loc],old[0])
        for r1,r2 in zip(records,earlier):
            for key in r1:
                if key!='ready' and r1[key]!=r2[key]:
                    raise ArithmeticError('prefix')
        assert flag==ok
    return result,axis[ask-1],records,ok


def describe(tag,block,h,names,records):
    return [dict(branch=tag,block=block,h=h,ticker=t,**r) for t,r in zip(names,records)]
