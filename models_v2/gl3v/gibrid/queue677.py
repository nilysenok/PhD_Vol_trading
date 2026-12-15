"""K680. Repeated mass on distinct days for fixed names."""
from functools import lru_cache
import numpy as np
from .screen591 import source
from .queue664 import indicators
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


from .queue671 import states
from .screen670 import prices, digest, PRIOR
import pandas as pd


def collision(w):
    F=w.sum(-1)
    U=F*F
    D=(w*w).sum(-1)
    R=2.*(w[...,1:]*np.cumsum(w[...,:-1],axis=-1)).sum(-1)
    err=abs(R+D-U)
    excess=np.maximum(0.,R-U*((w.shape[-1]-1.)/w.shape[-1]))
    if (R<0.).any() or (err>1.e-12).any() or (excess>1.e-12).any():
        raise ValueError('identity')
    return np.stack((R,F,U,D),axis=-1),err,excess


def repeated(q,recipient,idx):
    # Rows of q are unique calendar windows, idx maps requests to them.
    size=q.shape[1]
    have=(q>0).all(-1)
    if not have[idx,recipient].all():
        raise ValueError('own window')
    n=have.sum(1)[idx]-1
    if (n<8).any():
        raise ValueError('K677 coverage lost')
    good=np.ascontiguousarray(np.where(have[:,:,None],q,1))
    p=good/good.sum(-1,keepdims=True)
    a,b=np.triu_indices(size)
    w=np.ascontiguousarray(p[:,a,:]*p[:,b,:])
    val,err,excess=collision(w)
    live=have[:,a]&have[:,b]
    result=np.empty((len(idx),16))
    for i in range(size):
        ids=np.flatnonzero(recipient==i)
        if not len(ids):
            continue
        take=idx[ids]
        inc=(a==i)|(b==i)
        stats=[]
        for group in (inc&(a==b),inc&(a!=b),~inc&(a!=b)):
            cols=np.flatnonzero(group)
            at=(take[:,None],cols)
            use=live[at]
            stats.append((val[at]*use[:,:,None]).sum(1)/use.sum(1,keepdims=True))
        result[ids,:12]=np.stack(stats,axis=-1).reshape(len(ids),12)
    result[:,12]=n
    result[:,13]=(err*live).max(1)[idx]
    result[:,14]=(excess*live).max(1)[idx]
    result[:,15]=(have*(1<<np.arange(size))).sum(1)[idx]-(1<<recipient)
    return result


def compute(panel,axis,names):
    X,N,I,J,has,ok=states(panel,axis,names)
    z=np.zeros((*ok.shape,16))
    obs=X.astype(np.int64)
    obs[axis==BREAK,names.index('IRAO')]=-1
    windows=[]
    for i,name in enumerate(names):
        t=np.flatnonzero(has[:,i])
        if len(t)<=22:
            continue
        use=ok[t[22:],i]
        past=np.lib.stride_tricks.sliding_window_view(t,23)[use,:22]
        q=obs[past,i]
        pos=t[22:][use]
        np.testing.assert_array_equal(q.sum(axis=1)/22.,N[pos,i])
        windows.append(np.column_stack((pos,np.full(len(pos),i),past)))
    if windows and ok.any():
        w=np.vstack(windows)
        starts,idx=np.unique(w[:,2:],axis=0,return_inverse=True)
        profiles=obs[starts].transpose(0,2,1)
        z[w[:,0],w[:,1]]=repeated(profiles,w[:,1],idx.reshape(-1))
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
        out[take,at:at+6]=np.column_stack([z[:,j],w,a,z[:,3],z[:,6+j],z[:,9+j]])
        out[take,at+6:at+12]=1.
    if not np.isfinite(out).all():
        raise ValueError('nonfinite')
    rows=[]
    for i,r in enumerate(group):
        v=Z[take[:,i],i]
        c=v[:,12].astype(int)
        rows.append(dict(r,ready=len(v),minN=c.min() if len(v) else -1,maxN=c.max() if len(v) else -1,
                         minR=v[:,:3].min() if len(v) else -1.,maxR=v[:,:3].max() if len(v) else -1.,
                         error=v[:,13].max(initial=0.),excess=v[:,14].max(initial=0.)))
    if stop in raw.law and raw.law[stop]!=rows:
        raise ValueError('horizon drift')
    raw.law[stop]=rows
    return out,axis[ix],(axis[ix],X,N,I,J,take,Z),int(m)


def describe(tag,block,names,days,axis,net):
    for s,d,X,N,I,J,ok,z in zip(days,*net):
        for i,name in enumerate(names):
            vals=z[i,[*range(13),15]] if ok[i] else np.zeros(14)
            yield dict(branch=tag,block=block,s=str(s),d=str(d),ticker=name,
                       Q=X[i],N=N[i],I=I[i],J=J[i],ready=int(ok[i]),**dict(zip('S V A FS FV FA BS BV BA DS DV DA n mask'.split(),vals)))
