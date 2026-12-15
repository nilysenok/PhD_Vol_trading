"""K688. Direction preserved across training-date perturbations."""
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


from . import queue684 as influence


def nearest(lo,hi):
    return np.maximum(lo,0.)+np.minimum(hi,0.)


def project(f,choices):
    # Fixed order even for singleton physical prefixes.
    z=sum(f[:,k,None]*choices[None,:,k] for k in range(f.shape[1]))
    return nearest(z.min(1),z.max(1))


def box(f,lo,hi):
    a,b=f*lo,f*hi
    return nearest(np.minimum(a,b).sum(1),np.maximum(a,b).sum(1))


def borrowing(x,y,params,audit):
    L,b,_,_,_=params
    gram=L-22.*np.eye(6)
    H=22.*np.eye(6)+(gram.sum(0)-gram)/16.
    rhs=(b.sum(0)-b)/16.
    c=influence.solve(H,rhs,audit)
    xx=x[...,None]*x[...,None,:]
    xy=x*y[...,None]
    centre=influence.solve(H-(xx.sum(1,keepdims=True)-xx)/16.,
                           rhs-(xy.sum(1,keepdims=True)-xy)/16.,audit)
    return (influence.solve(L,b,audit),influence.solve(L,22.*c,audit),
            influence.solve(L,22.*centre,audit))


def laws(q,has,h,enhanced):
    beta=estimate(enhanced,DESIGNS[4],True)[1]
    study=influence.design(q,has,h)
    x,y=influence.pack(study)
    audit={}
    params=influence.setup(x,y,audit)
    np.testing.assert_allclose(params[-1],beta,rtol=1.e-9,atol=1.e-9)
    S,_,A,_=influence.impact(x,y,params,audit)
    b,j,jv=borrowing(x,y,params,audit)
    return beta,S,A,b,j,jv


def bounded(a,b):
    if (abs(a)>abs(b)+1.e-9).any() or ((a*b<0.)&(abs(a)>1.e-9)).any():
        raise ArithmeticError('contraction')


def values(x,z,p,history,expanded,fit,i,record):
    previous,d,y=history
    mu,tau,fixed=integrate(previous,d,x)
    mean=d.mean(0)
    ex=expanded.mean(0)
    def feature(t):
        full=augment(np.column_stack([mu,t,z]),p,mean,1.)-ex
        return full[:,DESIGNS[4]]
    f=feature(tau)
    fake=feature(fixed)
    beta,S,A,b,j,jv=fit
    coeff=beta[i]
    own=b[i]
    drift=np.vstack([coeff[3:],A[:,i,3:]])
    local=np.vstack([coeff[3:],S[:,i,3:]])
    shared=np.vstack([j[i],jv[:,i]])
    lo,hi=drift.min(0),drift.max(0)
    safe=nearest(lo,hi)
    bounded(safe,coeff[3:])
    record['Szero']=int((abs(safe)<=1.e-12).sum())
    if not len(f):
        return np.empty((0,3,6))
    def dot(u,v):
        return (u*v).sum(1)
    def measure(f):
        C=dot(f,coeff)
        trend=f[:,3:]
        before=dot(trend,coeff[3:])
        after=project(trend,drift)
        VL=box(trend,lo,hi)
        borrowed=dot(f,j[i])
        kept=project(f,shared)
        bounded(after,before)
        bounded(VL,after)
        bounded(kept,borrowed)
        raw=dot(f,own)
        base=C-before
        E=C-.5*before
        simple=nearest(local.min(0),local.max(0))
        result=np.stack([np.column_stack(line) for line in [
            (base+dot(trend,safe),base+dot(trend,simple),E,base,C),
            (base+after,base+VL,E,base,C),
            (raw+kept,dot(f,own+j[i]),dot(f,own+.5*j[i]),raw,C)]],axis=1)
        return result,((before,after),(borrowed,kept))
    original,pairs=measure(f)
    alternate=measure(fake)[0]
    for k,(before,after) in zip('VA',pairs):
        record[k+'zero']=int((abs(after)<=1.e-12).sum())
        record[k+'before']=abs(before).mean()
        record[k+'after']=abs(after).mean()
    return np.concatenate([original[:,:,:4],alternate[:,:,:1],original[:,:,4:]],axis=2)/y.mean()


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
        records.append(dict(n=n,ready=0,Szero=0,Vzero=0,Azero=0,
                            Vbefore=0.,Vafter=0.,Abefore=0.,Aafter=0.))
    out=np.zeros((len(ask),17,62))
    if not ok:
        return out,records,0
    fits=laws(q[:start],has[:start],h,enhanced)
    for i,r in enumerate(records):
        use=np.isfinite(z[ask,i])&np.isfinite(x[ask,i,0])
        r['ready']=int(use.sum())
        result=values(x[ask[use],i],z[ask[use],i],p[ask[use],i],rows[i],enhanced[i][1],fits,i,r)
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
                if key in ('n','Szero') and r1[key]!=r2[key]:
                    raise ArithmeticError('prefix')
        assert flag==ok
    return result,axis[ask-1],records,ok


def describe(tag,block,h,names,records):
    return [dict(branch=tag,block=block,h=h,ticker=t,**r) for t,r in zip(names,records)]
