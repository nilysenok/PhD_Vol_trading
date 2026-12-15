"""K678. Distinct peer pairs aligned on the recipient's calendar."""
from functools import lru_cache
import numpy as np
from .screen591 import source
from .queue664 import indicators
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


from .queue671 import states
from .screen670 import prices, digest, PRIOR
import pandas as pd


def two(q):
    pivot=np.partition(q,-2,axis=-1)[...,-2,None]
    higher=q>pivot
    tied=q==pivot
    return higher+tied*((2-higher.sum(-1,keepdims=True))/tied.sum(-1,keepdims=True))


def shares(q,other):
    q=np.ascontiguousarray(q)
    other=np.ascontiguousarray(other)
    if np.any(q<=0) or not np.issubdtype(q.dtype,np.integer):
        raise ValueError('own window')
    width=q.shape[1]
    have=np.all(other>0,axis=2)
    n=have.sum(1)
    if np.any(n<8):
        raise ValueError('donor support')
    p=q/q.sum(1,keepdims=True)
    pk=two(q)
    h=np.where(have[:,:,None],other,1)
    w=(h/h.sum(2,keepdims=True))*have[:,:,None]
    marker=two(h)*have[:,:,None]
    def contrasts(c,b):
        m=c.sum(1)/n[:,None]
        u=m-1./width
        z=p-m
        S=(u*u).sum(1)
        V=(z*z).sum(1)
        D=2.*(u*z).sum(1)
        pairs=b.sum(1)**2-(b*b).sum(1)
        A=(pk*pairs).sum(1)/(2*n*(n-1))-(2./width)**2
        return S,V,A,D
    S,V,A,D=contrasts(w,marker)
    G=(p*p).sum(1)
    C=(w*w).sum(2).sum(1)/n
    perm=(np.arange(width)[None,:]-np.arange(1,h.shape[1]+1)[:,None])%width
    U=contrasts(*(np.take_along_axis(v,perm[None,:,:],axis=2) for v in (w,marker)))
    err=abs(1./width+S+V+D-G)
    excess=np.maximum(0.,abs(D)-2.*np.sqrt(S*V))
    if (err>1.e-12).any() or (excess>1.e-12).any():
        raise ValueError('identity')
    return np.column_stack([S,V,A,D,G,C,n,*U[:3],err,excess])


def compute(panel,axis,names):
    X,N,I,J,has,ok=states(panel,axis,names)
    z=np.zeros((*ok.shape,12))
    obs=X.astype(np.int64)
    obs[axis==BREAK,names.index('IRAO')]=-1
    for i,name in enumerate(names):
        t=np.flatnonzero(has[:,i])
        if len(t)<=22:
            continue
        use=ok[t[22:],i]
        past=np.lib.stride_tricks.sliding_window_view(t,23)[use,:22]
        q=obs[past,i]
        pos=t[22:][use]
        np.testing.assert_array_equal(q.sum(axis=1)/22.,N[pos,i])
        peers=np.delete(obs,i,axis=1)[past].transpose(0,2,1)
        valid=(peers>0).all(axis=2).sum(axis=1)>=8
        ok[pos[~valid],i]=False
        z[pos[valid],i]=shares(q[valid],peers[valid])
        if not valid.all():
            raise ValueError('K677 coverage lost')
    return X,N,I,J,has,ok,z


def counts(arrays,stop):
    X,N,I,J,has,ok,_=arrays
    rows=[]
    for i in range(X.shape[1]):
        t=np.flatnonzero(has[:stop,i])
        both=ok[t[:-1],i]&ok[t[1:],i]
        cell=2*J[t[:-1][both],i]+J[t[1:][both],i]
        rows.append(dict(zip(('n00','n01','n10','n11'),np.bincount(cell,minlength=4))))
    return rows


class History:
    def __init__(self,panel,axis,names):
        self.names=names
        self.arrays=compute(panel,axis,names)
        self.xp={}
        self.fits={}
        self.law={}
        months=axis.astype('datetime64[M]').astype(int)
        for q in np.unique(months[axis>=np.datetime64('2015-01-01')]//3):
            idx=np.flatnonzero(months//3==q)
            for stop in (idx[0],idx[-1]):
                clipped=panel.loc[panel.date<axis[stop]].copy()
                prefix=compute(clipped,axis[:stop],names)
                for x,y in zip(prefix,self.arrays):
                    np.testing.assert_array_equal(x,y[:stop])
                params=counts(prefix,stop)
                if params!=counts(self.arrays,stop):
                    raise ValueError('future')
                if stop==idx[0]:
                    self.fits[stop]=params

    def anchor(self,h,days):
        issued,xp=self.xp[h,days[0]]
        n=len(days)
        if not np.array_equal(days,issued[:n]) or xp.shape!=(len(issued),17) or not (xp[:n]>0.).all():
            raise ValueError('XP date')
        return xp[:n]


@lru_cache(maxsize=2)
def panel_data(end):
    tag={'2016-12-31':'full','2018-12-31':'T2019'}[end]
    panel=source(end)
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    raw=History(panel,axis,sorted(panel.ticker.unique()))
    ref=pd.read_csv(PRIOR/'dates.csv',dtype={'block':str}).set_index(['branch','block']).sort_index()
    for (b,h),mat in prices(tag).items():
        days=ref.loc[(tag,b),'s'].to_numpy('datetime64[D]')
        period=pd.Period(b,freq='Q' if 'Q' in b else 'Y')
        a,z=np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
        np.testing.assert_array_equal(days,axis[(axis>=a)&(axis<=z)])
        raw.xp[h,days[0]]=days,mat
    return panel,axis,raw


def extract(axis,raw,names,days,cut,h):
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut or names!=raw.names:
        raise ValueError('history')
    stop=axis.searchsorted(cut)
    group=raw.fits[stop]
    X,N,I,J,has,ok,Z=(a[ix] for a in raw.arrays)
    m=min(min(r.values()) for r in group)
    take=ok&(m>0)
    out=np.zeros((*ok.shape,62))
    xp=raw.anchor(h,days)
    a=(X[take]-N[take])/(X[take]+N[take])
    w=np.log(xp[take]*1.e12/N[take])
    z=Z[take]
    for j in range(3):
        at=26+12*j
        out[take,at:at+6]=np.column_stack([z[:,j],w,a,z[:,4],z[:,7+j],z[:,5]])
        out[take,at+6:at+12]=1.
    if not np.isfinite(out).all():
        raise ValueError('nonfinite')
    rows=[]
    for i,r in enumerate(group):
        v=Z[take[:,i],i]
        c=v[:,6].astype(int)
        rows.append(dict(r,ready=len(v),minN=c.min() if len(v) else -1,maxN=c.max() if len(v) else -1,
                         negative=(v[:,3]<0).sum(),positive=(v[:,3]>0).sum(),
                         error=v[:,10].max(initial=0.),excess=v[:,11].max(initial=0.)))
    if stop in raw.law and raw.law[stop]!=rows:
        raise ValueError('horizon drift')
    raw.law[stop]=rows
    return out,axis[ix],(axis[ix],X,N,I,J,take,Z),int(m)


def describe(tag,block,names,days,axis,net):
    for s,d,X,N,I,J,ok,z in zip(days,*net):
        for i,name in enumerate(names):
            vals=z[i,:7] if ok[i] else np.zeros(7)
            yield dict(branch=tag,block=block,s=str(s),d=str(d),ticker=name,
                       Q=X[i],N=N[i],I=I[i],J=J[i],ready=int(ok[i]),**dict(zip('SVADGCn',vals)))
