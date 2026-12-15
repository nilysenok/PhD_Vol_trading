"""K717. Crossed random reference scales and date overlap."""
import numpy as np
from hashlib import sha256
from . import queue711

CHANNELS=queue711.CHANNELS


def measure(raw,k):
    if (k<0).any() or (k>len(raw)).any():
        raise ValueError('query')
    one,x1=queue711.before(raw,k)
    two=np.zeros_like(one)
    slots=np.full((len(k),17,44),-1,dtype=np.int32)
    for i,series in enumerate(raw.T):
        pos=np.flatnonzero(series!=-1)
        if len(pos)<45:
            continue
        windows=np.lib.stride_tricks.sliding_window_view(pos,44)
        n=pos.searchsorted(k)
        active=n>=45
        past=windows[n[active]-45]
        slots[active,i]=past
        z=np.sort(series[past[:,:22]],axis=1)
        two[active,i]=np.where(z[:,0]>=0,z[:,10]+z[:,11],0)
    prior=np.full_like(one,-1)
    prior[k>0]=raw[k[k>0]-1]
    x2=[]
    for i in range(17):
        take=np.arange(17)!=i
        x2.append(queue711.classify(prior[:,take],two[:,take]))
    return np.stack((one,two),axis=-1),np.stack((x1,np.stack(x2,axis=1)),axis=2),slots


def geometry(h,slots):
    joint=h.min(2)>0
    if not ((slots[joint][:,0]>=0).all() and (np.diff(slots[joint],axis=1)>0).all()):
        raise ValueError('calendar')
    def loo(a):
        return a.sum(1,keepdims=True)-a
    changes=loo(joint&(h[:,:,0]!=h[:,:,1]))
    delta=np.abs(h[:,:,0]-h[:,:,1])
    dist=loo(np.divide(delta,h.sum(2),out=np.zeros_like(delta,dtype=float),where=joint))
    overlap=np.zeros_like(changes)
    for j in range(len(h)):
        times=slots[j,joint[j]]
        if not len(times) or times[:,21].max()<times[:,22].min():
            continue
        for i in range(17):
            t=slots[j,joint[j]&(np.arange(17)!=i)]
            overlap[j,i]=len(np.intersect1d(t[:,:22],t[:,22:]))
    return np.stack([loo(joint),changes,overlap],axis=-1),dist


def annual(tag,yr,days,names,h,x,slots):
    a,d=geometry(h,slots)
    for year in range(2015,yr+1):
        m=days.astype('datetime64[Y]')==np.datetime64(str(year))
        for i,name in enumerate(names):
            n,c,o=a[m,i].T
            yield dict(branch=tag,year=year,ticker=name,requests=m.sum(),donors=n.sum(),
                       full=(n==16).sum(),changes=c.sum(),distance=d[m,i].sum(),
                       overlap=(o>0).sum(),total=o.sum(),peak=o.max(),
                       geo_sha=sha256(a[m,i].astype('<u2').tobytes()).hexdigest(),
                       x_sha=sha256(x[m,i,:,1:].tobytes()).hexdigest())


def moments(row):
    if row.shape[1]!=4 or (row>2).any():
        raise ValueError('mark')
    a=row[(row<2).all(1)].astype('i8')
    n=len(a)
    x,y,z,t=a.T
    freq=np.bincount(a@np.array([8,4,2,1]),minlength=16)
    fields=dict(pairs=len(row),n11=((row[:,0]<2)&(row[:,2]<2)).sum(),
                n22=((row[:,1]<2)&(row[:,3]<2)).sum(),n=n,dx=(x!=y).sum(),
                dz=(z!=t).sum(),both=((x!=y)&(z!=t)).sum(),
                **{'f'+str(i):j for i,j in enumerate(freq)},sha256=sha256(row.astype('u1').tobytes()).hexdigest())
    def cov(u,w):
        return n*(u@w)-u.sum()*w.sum()
    terms=[]
    for key,u,w in [('11',x,z),('12',x,t),('21',y,z),('22',y,t)]:
        v=cov(u,w)
        terms.append(v)
        denom=int(u.sum())*(n-int(u.sum()))
        fields['c'+key]=v/(n*n) if n else None
        fields['g'+key]=(int(v)**2/(n*n*denom) if denom else (0. if n else None))
    diag=terms[0]+terms[3]
    cross=terms[1]+terms[2]
    gap=diag-cross
    if gap!=cov(x-y,z-t):
        raise ValueError('identity')
    for key,v in [('diag',diag),('cross',cross),('gap',gap)]:
        fields[key]=v/(2*n*n) if n else None
        if key!='diag':
            fields['sign_'+key]=int(np.sign(v)) if n else None
    return fields


def support(key,names,v,w,ask):
    valid=(~np.isnat(v))&(w<2).all(2)
    counts=dict(origins=valid.any(1).sum(),pooled=len(np.unique(v[valid])))
    for j,a in enumerate(('x1','x2','z1','z2')):
        for b in (0,1):
            counts[a+str(b)]=len(np.unique(v[valid&(w[:,:,j]==b)]))
    ready=min(counts.values())>=2 and min(counts['origins'],counts['pooled'])>=22
    good=(ask<2).all(-1)
    for i,name in enumerate(names):
        n=valid[:,i].sum()
        ok=good[:,i].sum()
        yield dict(**key,ticker=name,pairs=n,usable=ok,**counts,active=int(ready and n and ok>0))
