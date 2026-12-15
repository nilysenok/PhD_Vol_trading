"""K677. Conditional time of risk accumulation."""
from functools import lru_cache
import numpy as np
from .screen591 import source
from .queue664 import indicators
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


from .queue671 import states
from .screen670 import prices, digest, PRIOR
import pandas as pd


def timing(q):
    n=q.shape[1]
    if n<2 or not (q>0).all() or not np.issubdtype(q.dtype,np.integer):
        raise ValueError('window')
    B=q.sum(axis=1)
    H=n*q>B[:,None]
    u=(2.*np.arange(1,n+1)-n-1.)/(n-1.)
    def group(use):
        k=use.sum(axis=1)
        level=np.divide((use*q).sum(axis=1),k,out=B/n,where=k>0)
        drift=((q-level[:,None])*use*u).sum(axis=1)/B
        return level,drift
    high,V=group(H)
    low,A=group(~H)
    S=(H*u).sum(axis=1)*(high-low)/B
    T=(q*u).sum(axis=1)/B
    T[np.ptp(q,axis=1)==0]=0.
    G=((q/B[:,None])**2).sum(axis=1)
    err=abs(S+V+A-T)
    if (err>1.e-12).any() or (abs(T)>1.+1.e-12).any():
        raise ValueError('mass')
    return np.column_stack([S,V,A,T,G]),H.sum(axis=1),err


def compute(panel,axis,names):
    X,N,I,J,has,ok=states(panel,axis,names)
    z=np.zeros((*ok.shape,10))
    for i,name in enumerate(names):
        t=np.flatnonzero(has[:,i])
        if len(t)<=22:
            continue
        past=np.lib.stride_tricks.sliding_window_view(X[t,i].astype(np.int64),23)[:,:22]
        use=ok[t[22:],i]
        q=past[use]
        pos=t[22:][use]
        np.testing.assert_array_equal(q.sum(axis=1)/22.,N[pos,i])
        direct,n,err=timing(q)
        mix=timing(np.column_stack([q[:,::2],q[:,1::2]]))[0][:,:3]
        z[pos,i]=np.column_stack([direct,mix,n,err])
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
        out[take,at:at+6]=np.column_stack([z[:,j],w,a,z[:,4],z[:,5+j],z[:,3]])
        out[take,at+6:at+12]=1.
    if not np.isfinite(out).all():
        raise ValueError('nonfinite')
    rows=[]
    for i,r in enumerate(group):
        v=Z[take[:,i],i]
        c=v[:,8].astype(int)
        rows.append(dict(r,ready=len(v),minH=c.min() if len(v) else -1,maxH=c.max() if len(v) else -1,
                         singleH=(c==1).sum(),singleD=(c==21).sum(),error=v[:,9].max(initial=0.),
                         peakT=abs(v[:,3]).max(initial=0.)))
    if stop in raw.law and raw.law[stop]!=rows:
        raise ValueError('horizon drift')
    raw.law[stop]=rows
    return out,axis[ix],(axis[ix],X,N,I,J,take,Z),int(m)


def describe(tag,block,names,days,axis,net):
    for s,d,X,N,I,J,ok,z in zip(days,*net):
        for i,name in enumerate(names):
            vals=z[i,:5] if ok[i] else np.zeros(5)
            yield dict(branch=tag,block=block,s=str(s),d=str(d),ticker=name,
                       Q=X[i],N=N[i],I=I[i],J=J[i],ready=int(ok[i]),**dict(zip('SVATG',vals)))
