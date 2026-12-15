"""K663. Adjacent amplitudes for a session with a fixed multiset of returns."""
from functools import lru_cache
import numpy as np
import pandas as pd
from . import bv558 as audit
from .joint614 import BREAK
from .queue646 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,apply,contrast,cosine)
from .queue650 import pack19


def transitions(stamp,price):
    if len(stamp)!=len(price) or np.any(stamp[1:]<=stamp[:-1]) or np.isnat(stamp).any():
        raise ValueError('order')
    if not (np.isfinite(price)&(price>0.)).all():
        raise ValueError('price')
    day=stamp.astype('datetime64[D]')[1:]
    return day,np.log(price[1:]/price[:-1])


def grid(axis,sources):
    slots=[]
    width=4
    for stamp,price in sources:
        day,r=transitions(stamp,price)
        j=axis.searchsorted(day)
        if (j>=len(axis)).any() or (axis[j]!=day).any():
            raise ValueError('unknown date')
        k=np.arange(len(day))
        slot=k-np.maximum.accumulate(np.where(np.r_[True,day[1:]!=day[:-1]],k,0))
        width=max(width,int(slot.max(initial=0))+1)
        slots.append((j,slot,r))
    out=np.full((len(axis),len(slots),width),np.nan)
    for i,(j,slot,r) in enumerate(slots):
        out[j,i,slot]=r
    return out


def prefix(sources,s,d,raw):
    for i,(stamp,price) in enumerate(sources):
        end=stamp.searchsorted(s)
        start=max(0,stamp[:end].searchsorted(d)-1)
        day,r=transitions(stamp[start:end].copy(),price[start:end].copy())
        np.testing.assert_array_equal(raw[i,np.isfinite(raw[i])],r[day==d])


@lru_cache(maxsize=2)
def panel_data(end):
    if end not in ('2016-12-31','2018-12-31'):
        raise ValueError('development')
    panel=audit.matrix(end)
    refs=pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'],verify_integrity=True)
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    sources=[]
    sha=audit.digest(panel[audit.KEY+['rv']])
    for name,group in panel.groupby('ticker',sort=True):
        expected=refs.loc[end,name]
        bars=audit.read(name,end)
        if (sha!=expected.rv_sha or len(bars)!=expected.rows or audit.digest(bars)!=expected.sha256
            or audit.digest(group)!=expected.source_sha or bars.timestamp.max().normalize()>pd.Timestamp(end)):
            raise ValueError('source')
        rebuilt=audit.rebuild(bars)
        _,issue=audit.compare(group.drop(columns='ticker').set_index('date'),rebuilt)
        if len(issue) or audit.digest(rebuilt.reset_index())!=expected.derived_sha:
            raise ValueError('A558')
        sources.append((bars.timestamp.to_numpy('datetime64[ns]'),bars.close.to_numpy(float)))
    assert len(sources)==17
    return panel,axis,(grid(axis,sources),sources)


def adj(x,y):
    return .5*np.sum(x[:,1:]*y[:,:-1]+x[:,:-1]*y[:,1:],axis=1)


def perm(x,y):
    return (x.sum(axis=1)*y.sum(axis=1)-(x*y).sum(axis=1))/x.shape[1]


def family(r,q,bv):
    c=np.pi/(2.*q)
    first=abs(r[:,0])
    x=abs(r[:,1:])
    y=x*(r[:,1:]<0.)
    i=np.r_[np.arange(0,x.shape[1],2),np.arange(1,x.shape[1],2)]
    e=np.stack((c*adj(x,x),c*first*x[:,0],c*adj(x,y)),axis=1)
    u=np.stack((c*perm(x,x),c*first*x.mean(axis=1),c*perm(x,y)),axis=1)
    xp,yp=np.ascontiguousarray(x[:,i]),np.ascontiguousarray(y[:,i])
    l=np.stack((c*adj(xp,xp),c*first*x[:,1],c*adj(xp,yp)),axis=1)-u
    g=np.broadcast_to(np.maximum(q-bv,0.)[:,None]/q[:,None],e.shape)
    z=np.stack((first**2/q,e[:,0],np.sum(np.minimum(r,0.)**2,axis=1)/q),axis=1)
    result=np.stack((e-u,l,e,g,u,z),axis=-1)
    np.testing.assert_allclose((e-u)[:,:2].sum(axis=1),bv/q-u[:,:2].sum(axis=1),atol=1.e-13)
    return result


def measure(raw,dates,names):
    if np.isinf(raw).any():
        raise ValueError('returns')
    seen=np.isfinite(raw)
    n=seen.sum(axis=-1)
    if not np.array_equal(seen,np.arange(raw.shape[-1])<n[...,None]):
        raise ValueError('hole in packed returns')
    z=np.where(seen,raw,0.)
    q=np.zeros(n.shape)
    bv=np.zeros(n.shape)
    neg=np.zeros(n.shape)
    for k in np.unique(n):
        use=n==k
        r=z[use][:,:k].copy()
        q[use]=(r*r).sum(axis=-1)
        bv[use]=(np.pi/2)*abs(r[:,1:]*r[:,:-1]).sum(axis=-1)
        neg[use]=(np.minimum(r,0.)**2).sum(axis=-1)
    jump=np.maximum(q-bv,0.)
    good=(n>=4)&(q>0)&~((np.array(names)=='IRAO')&(dates[:,None]==BREAK))
    info=np.stack((n,q,bv,jump,neg,z[:,:,0]**2,good),axis=2)
    result=np.zeros((*q.shape,62))
    for k in np.unique(n[good]):
        use=good&(n==k)
        values=family(z[use][:,:k],q[use],bv[use])
        for j in range(3):
            start=26+12*j
            result[use,start:start+6]=values[:,j]
            result[use,start+6:start+12]=1.
    return result,info


def extract(axis,raw,names,days,cut,h):
    grid0,sources=raw
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut:
        raise ValueError('history')
    stamps=axis[ix]
    x,info=measure(grid0[ix],stamps,names)
    for j in (0,-1):
        prefix(sources,days[j],stamps[j],grid0[ix[j]])
        width=max(4,int(info[j,:,0].max()))
        a,b=measure(grid0[ix[j]:ix[j]+1,:,:width].copy(),stamps[[j]],names)
        np.testing.assert_array_equal(a[0],x[j])
        np.testing.assert_array_equal(b[0],info[j])
    return x,stamps,info,None


def describe(tag,block,names,days,axis,spans):
    fields='n q bv jump neg first ready'.split()
    for s,record in zip(days,spans):
        for ticker,values in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,**dict(zip(fields,values)))
