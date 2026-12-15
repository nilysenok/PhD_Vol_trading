"""K665. Recipient contrasts on matched trading breaks, development only."""
from functools import lru_cache
import numpy as np
from . import queue661 as parent
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


def clock(axis,sources):
    a=np.full((len(axis),len(sources),2),-1,dtype=np.int64)
    for i,(stamp,_,_) in enumerate(sources):
        if not len(stamp):
            continue
        day=stamp.astype('datetime64[D]')
        ix=np.flatnonzero(np.r_[True,day[1:]!=day[:-1]])
        pos=axis.searchsorted(day[ix])
        seconds=stamp.astype('datetime64[s]').astype(np.int64)
        a[pos,i,1]=seconds[ix]
        a[pos[1:],i,0]=seconds[ix[1:]-1]
    return a


def scales(info,times,axis,names):
    sig=np.zeros(info.shape[:2])
    for i,name in enumerate(names):
        ix=np.flatnonzero(times[:,i,1]!=-1)
        if len(ix)<=22:
            continue
        prev=ix[np.arange(len(ix)-22)[:,None]+np.arange(22)]
        valid=(name!='IRAO')|~(axis[prev]==BREAK).any(axis=1)
        sig[ix[22:],i]=np.where(valid,np.sqrt(info[prev,i,1].mean(axis=1)),0.)
    return sig


def median(v,mask,n):
    a=np.sort(np.where(mask,v[:,None,:],np.inf),axis=-1)
    def kth(ix):
        return np.take_along_axis(a,np.maximum(ix,0)[...,None],axis=-1)[...,0]
    return np.where(n>0,(kth(n//2)+kth((n-1)//2))*.5,0.)


def dispersion(x,n):
    u=abs(x)
    s=u.sum(axis=-1)
    return np.maximum((u*u).sum(axis=-1)/np.where(s>0.,s*s,1.)-1./np.maximum(n,1),0.)


def rotate(values,keep):
    idx=np.arange(keep.shape[-1])
    j=np.where(keep,idx,-1)
    before=np.roll(np.maximum.accumulate(j,axis=-1),1,axis=-1)
    before=np.where(before<0,j.max(axis=-1,keepdims=True),before)
    return np.where(keep,np.take_along_axis(values,before,axis=-1),0.)


def lag(a):
    prev=np.zeros_like(a)
    prev[1:]=a[:-1]
    return prev


def signals(raw,times,ok):
    G,A,Z,W,R=raw.transpose(2,0,1)
    keep=(ok[:,:,None]&ok[:,None,:]&~np.eye(ok.shape[1],dtype=bool)
          &(times[:,:,None,:]==times[:,None,:,:]).all(axis=-1))
    n=keep.sum(axis=-1)
    go=n>=8
    mask=(keep*(1<<np.arange(ok.shape[1]))).sum(axis=-1)
    zeros=(keep&(G[:,None,:]==0.)).sum(axis=-1)
    eligible=keep&go[:,:,None]
    count=eligible.cumsum(axis=0)
    denom=np.maximum(n,1)
    def mean(x):
        return x.sum(axis=-1)/denom
    m,ma,mr=(median(v,keep,n) for v in (G,A,R))
    e=A-ma
    def residual(v,med):
        return np.where(eligible,v[:,None,:]-med[:,:,None],0.)
    def contribution(x):
        fit=(x*e[:,:,None]).cumsum(axis=0)/(22.+(x*x).cumsum(axis=0))
        beta=np.where(eligible,lag(fit),0.)
        centered=np.where(eligible,beta-mean(beta)[:,:,None],0.)
        return mean(x*centered),mean(x*rotate(centered,eligible)),fit
    x=residual(G,m)
    d,dr,fit=contribution(x)
    alt,_,fit_r=contribution(residual(R,mr))
    ha=dispersion(residual(A,ma),n)
    h=dispersion(x,n)
    groups=(((m-G)*A,(ma-A)*G,(mr-G)*A,G*A,(m-G)*Z,(m-G)*W),
            (h*abs(A),ha*abs(A),mean(abs(x))*abs(A),abs(x).max(axis=-1)*abs(A),h,abs(A)),
            (abs(e-d),abs(e-dr),abs(e),abs(d),abs(e+d),abs(e-alt)))
    features=np.zeros((*ok.shape,62))
    for j,row in enumerate(groups):
        k=26+12*j
        features[go,k:k+6]=np.stack(row,axis=-1)[go]
        features[go,k+6:k+12]=1.
    prev=lag(count)
    mi=np.where(keep,prev,len(ok)+1).min(axis=-1)
    mx=np.where(keep,prev,0).max(axis=-1)
    details=np.stack((m,ma,mr,h,ha,e,d,dr,alt,mi,mx),axis=-1)
    graph=np.concatenate((times,np.stack((n,mask,zeros,go),axis=-1),
                          np.where(go[:,:,None],details,0.)),axis=-1)
    return features,graph,np.stack((count,fit,fit_r),axis=-1)


def compute(axis,sources,names):
    times=clock(axis,sources)
    _,info=parent.measure(parent.grid(axis,sources),axis,names)
    sig=scales(info,times,axis,names)
    ok=(info[:,:,9]>0.)&(sig>0.)
    v=info[:,:,[4,5,7,8,6]]
    size=sig[:,:,None]+abs(v)
    raw=v/np.where(size>0.,size,1.)
    return signals(raw,times,ok)


def assemble(axis,sources,names):
    return sources,compute(axis,sources,names),set()


@lru_cache(maxsize=2)
def panel_data(end):
    panel,axis,(_,sources)=parent.panel_data(end)
    return panel,axis,assemble(axis,sources,sorted(panel.ticker.unique()))


def extract(axis,raw,names,days,cut,h):
    sources,arrays,checked=raw
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut:
        raise ValueError('history')
    for j in (0,-1):
        stop=ix[j]+1
        if stop not in checked:
            clipped=[tuple(v[:t[0].searchsorted(days[j])].copy() for v in t) for t in sources]
            other=compute(axis[:stop].copy(),clipped,names)
            for x,y in zip(arrays,other):
                np.testing.assert_array_equal(x[:stop],y)
            checked.add(stop)
    return arrays[0][ix],axis[ix],arrays[1][ix],arrays[2][ix[-1]]


def describe(tag,block,names,days,axis,net):
    fields='prior start n mask zeros ready m mA mR H HA e D Drot DR mincount maxcount'.split()
    for s,record in zip(days,net):
        for ticker,values in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,**dict(zip(fields,values)))


def pairs(tag,block,names,meta):
    for i,ticker in enumerate(names):
        for j,donor in enumerate(names):
            n,a,b=meta[i,j]
            yield dict(branch=tag,block=block,ticker=ticker,donor=donor,count=int(n),theta=a,thetaR=b)
