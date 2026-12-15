"""K664. Residual information in the first observed opening."""
from functools import lru_cache
import numpy as np
import pandas as pd
from . import bv558 as audit, queue660 as parent
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19,transitions)


def opens(axis,sources):
    out=np.zeros((len(axis),len(sources),3))
    for i,(stamp,price,op) in enumerate(sources):
        if len(op)!=len(stamp) or not (np.isfinite(op)&(op>0.)).all():
            raise ValueError('open')
        day=stamp.astype('datetime64[D]')
        k=np.flatnonzero(day[1:]!=day[:-1])+1
        k=k[k+2<len(day)]
        k=k[day[k+2]==day[k]]
        ix=axis.searchsorted(day[k])
        out[ix,i,0]=np.log(op[k]/price[k-1])
        out[ix,i,1]=np.log(price[k]/op[k])
        step=np.timedelta64(10,'m')
        out[ix,i,2]=((stamp[k+1]-stamp[k]==step)&(stamp[k+2]-stamp[k+1]==step))
    return out


def grid(axis,sources):
    return parent.grid(axis,[v[:2] for v in sources]),opens(axis,sources)


@lru_cache(maxsize=2)
def panel_data(end):
    panel,axis,(arr,saved)=parent.panel_data(end)
    refs=pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'],verify_integrity=True)
    sources=[]
    for name,pair in zip(sorted(panel.ticker.unique()),saved):
        bars=audit.read(name,end)
        if audit.digest(bars)!=refs.loc[end,name].sha256:
            raise ValueError('open SHA')
        sources.append((*pair,bars.open.to_numpy(float)))
    return panel,axis,((arr,opens(axis,sources)),sources)


def family(g,a,r,z,w,q,jump):
    b=g-a
    h=(g*a<0.).astype(float)
    def f(x):
        return x/(q+x)
    def t(u,v):
        den=u*u+v*v
        return 2.*u*v/np.where(den>0.,den,1.)
    m=f(2.*abs(g*a))
    tz=t(b,z)
    sg=np.sign(g)*np.sign(a)
    out=np.stack([np.column_stack(row) for row in (
        (m,f(2.*abs(g*z)),f(g*g),f(a*a),f(g*g+a*a),sg),
        (h*tz,h*t(b,w),h*t(r,z),tz,m,h),
        (np.sign(g)*m*h,np.sign(r)*m*h,m*h,np.sign(g),np.sign(r),h))],axis=1)
    root=np.sqrt(q)
    base=np.column_stack((r/root,r*r/q,z/root,abs(z)/root,sg,jump/q))
    return out,base


def measure(raw,dates,names):
    arr,meta=raw
    n=np.isfinite(arr).sum(axis=-1)
    if np.isinf(arr).any() or not np.array_equal(np.isfinite(arr),np.arange(arr.shape[2])<n[...,None]):
        raise ValueError('bad transitions')
    q,bv=np.zeros(n.shape),np.zeros(n.shape)
    for k in np.unique(n):
        use=n==k
        row=arr[use][:,:k].copy()
        q[use]=(row*row).sum(axis=1)
        bv[use]=np.pi/2*abs(row[:,1:]*row[:,:-1]).sum(axis=1)
    jump=np.maximum(q-bv,0.)
    good=(n>=4)&(meta[:,:,2]>0)&(q>0)&~((np.array(names)=='IRAO')&(dates[:,None]==BREAK))
    result=np.zeros((*q.shape,62))
    info=np.zeros((*q.shape,16))
    info[:,:,:4]=np.stack((n,q,bv,jump),axis=-1)
    g,a=meta[good,:2].T
    r,z,w=arr[good,:3].T
    np.testing.assert_allclose(r,g+a,atol=2.e-15,rtol=1.e-13)
    v,u=family(g,a,r,z,w,q[good],jump[good])
    info[good,4:9]=np.column_stack((g,a,r,z,w))
    info[good,9]=1.
    info[good,10:]=result[good,:6]=u
    for j in range(3):
        start=26+12*j
        result[good,start:start+6]=v[:,j]
        result[good,start+6:start+12]=1.
    return result,info


def extract(axis,raw,names,days,cut,h):
    (arr,meta),sources=raw
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut:
        raise ValueError('history')
    stamps=axis[ix]
    x,info=measure((arr[ix],meta[ix]),stamps,names)
    for j in (0,-1):
        clipped=[]
        for i,(stamp,price,op) in enumerate(sources):
            stop=stamp.searchsorted(days[j])
            start=max(0,stamp[:stop].searchsorted(stamps[j])-1)
            part=tuple(p[start:stop].copy() for p in (stamp,price,op))
            day,r=transitions(*part[:2])
            row=arr[ix[j],i]
            np.testing.assert_array_equal(row[np.isfinite(row)],r[day==stamps[j]])
            clipped.append(part)
        m=opens(stamps[[j]],clipped)
        np.testing.assert_array_equal(m[0],meta[ix[j]])
        width=max(4,int(info[j,:,0].max()))
        a,b=measure((arr[ix[j]:ix[j]+1,:,:width].copy(),m),stamps[[j]],names)
        np.testing.assert_array_equal(a[0],x[j])
        np.testing.assert_array_equal(b[0],info[j])
    return x,stamps,info,None


def project(data,x):
    ids,old=data[2],data[4]
    prior,new=old.copy(),x.copy()
    rows=[]
    for j,key in enumerate(CHANNELS):
        ix=26+12*j
        cols=list(range(ix+1,ix+6))+[k for k in range(6) if j or k!=4]
        use=ready(old,j)
        y=old[use][:,[ix]+cols].copy()
        for i in range(17):
            mask=ids[use]==i
            if mask.any():
                y[mask]-=y[mask].mean(axis=0)
        beta=np.zeros(len(cols))
        rank=0
        if len(y):
            beta,_,rank,_=np.linalg.lstsq(y[:,1:],y[:,0],rcond=1.e-12)
        def fitted(a):
            return np.sum(a[:,cols]*beta,axis=1)
        for dest,source in ((prior,old),(new,x)):
            keep=ready(source,j)
            dest[keep,ix]-=fitted(source[keep])
        res=y[:,0]-np.sum(y[:,1:]*beta,axis=1)
        sign=old[use,53]*old[use,55]
        rows.append(dict(signal=key,rank=rank,before=np.sum(y[:,0]**2),after=np.sum(res**2),
                         negative=int((sign<0).sum()),positive=int((sign>0).sum()),
                         **{f'beta{k}':v for k,v in enumerate(np.pad(beta,(0,11-len(beta))))}))
    return (*data[:4],prior),new,rows


def describe(tag,block,names,days,axis,spans):
    fields='n q bv jump g a r z w ready W0 W1 W2 W3 W4 W5'.split()
    for s,record in zip(days,spans):
        for ticker,values in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,**dict(zip(fields,values)))
