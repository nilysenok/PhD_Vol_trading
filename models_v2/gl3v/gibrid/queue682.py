"""K685. Personal response to the conditional market distribution."""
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


def values(x,z,history,coefs,i):
    previous,d,y=history
    mu,tau,fixed=integrate(previous,d,x)
    features=np.column_stack([mu,tau,z])-d.mean(0)
    answer=np.empty((len(x),3,6))
    for k,(common,slopes,linear) in enumerate(coefs):
        part=features if k==2 else features[:,:2]
        short=features[:,[0,2]] if k==2 else features[:,:1]
        def impact(f,b):
            return (f*b).sum(1)/y.mean()
        R=impact(part,slopes[i])
        L=impact(part,slopes[(i+1)%17])
        E=impact(short,linear[i])
        G=impact(part,common)
        alt=part.copy()
        alt[:,1]=fixed-d[:,1].mean()
        U=impact(alt,slopes[i])
        C=answer[:,1,0] if k==2 else mu/d[:,0].mean()-1.
        np.testing.assert_allclose(R-U,slopes[i,1]*(tau-fixed)/y.mean(),rtol=0.,atol=1.e-9)
        answer[:,k]=np.column_stack([R,L,E,G,U,C])
    return answer


def raw_features(q,has,start,ask,h):
    if start>ask[0] or ask[-1]>len(q):
        raise ValueError('cut')
    x,a=prior.states(q)
    d,z=personal(q)
    m,v=prior.outcomes(q[:start],has[:start],a[:start],h)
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
        means=data.mean(0) if n else np.zeros(3)
        records.append(dict(n=n,high=high,M=means[0],W=means[1],z=means[2],Y=Y.mean() if n else 0.,
                       SM=0.,SW=0.,VM=0.,VW=0.,AM=0.,AW=0.,Az=0.,ready=0))
    out=np.zeros((len(ask),17,62))
    if not ok:
        return out,records,0
    fits=[]
    for k in range(3):
        long,short=([0,1,2],[0,2]) if k==2 else ([0,1],[0])
        fits.append((*estimate(rows,long,k>0),estimate(rows,short,k>0)[1]))
    for i,r in enumerate(records):
        for s,(_,slopes,_) in zip('SVA',fits):
            r.update({s+k:val for k,val in zip('MWz',slopes[i])})
        use=np.isfinite(z[ask,i])&np.isfinite(x[ask,i,0])
        r['ready']=int(use.sum())
        result=values(x[ask[use],i],z[ask[use],i],rows[i],fits,i)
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
