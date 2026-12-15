"""K723. Shape restrictions without any realised responses."""
from hashlib import sha256
import numpy as np
from .queue711 import quantized

AXES='I II III J U O II0 III0'.split()
FLAGS='enabled sign sign0 peer peer0 capped ready ready0'.split()
AUX='largest effective'.split()
EPS=1.e-10


def centers(panel,names,days):
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    raw=quantized(panel,axis,names)
    values=np.zeros((len(days),17,2))
    for j,row in enumerate(raw.T):
        ix=row!=-1
        series=row[ix]
        stops=axis[ix].searchsorted(days)
        if len(series)<22:
            continue
        chunks=np.lib.stride_tricks.sliding_window_view(series,22)
        for k in range(2):
            start=stops-22*(k+1)
            ok=start>=0
            samples=np.sort(chunks[start[ok]],axis=1)
            values[ok,j,k]=np.where(samples[:,0]<0,0,samples[:,10]+samples[:,11])/2.e12
    return values


def shift(g,f):
    if (g<=0).any():
        raise ValueError('reconstruction')
    return (g-f)/(g+f)


def relative(f,b):
    a,m,z=f
    sign=np.sign(a-b)
    u=abs(a-b)
    v=sign*(m-b)
    ok=(b>0)&(u>0)&(v>=0)&(v<=u)
    ratio=np.divide(v,u,out=np.zeros_like(u),where=ok)
    def clipped(lo):
        fitted=b+sign*np.clip(sign*(z-b),lo,v)
        return shift(np.where(ok,fitted,z),z)
    simple=clipped(0.)
    return np.where(ok,sign,0),clipped(v*ratio**4.25)-simple,simple


def transfer(f,x,lower,t,t0,z0):
    a,mid,last=f
    result=np.zeros((*x.shape,5))
    for i in range(17):
        take=np.arange(17)!=i
        weights=t0[:,take]**2
        d=weights.sum(1)
        n=(t0[:,take]*z0[:,take]).sum(1)
        ok=(d>1.e-14)&(x[:,i]<1)
        q=np.clip(n[ok]/d[ok],0,1)
        g=a[ok,i]*(lower[ok,i]+t[ok,i]*q)
        own=np.clip(last[ok,i],a[ok,i]*lower[ok,i],mid[ok,i])
        result[ok,i,0]=shift(g,last[ok,i])-shift(own,last[ok,i])
        result[ok,i,1]=1
        result[ok,i,2]=(n[ok]<=0)|(n[ok]>=d[ok])
        result[ok,i,3]=weights[ok].max(1)/d[ok]
        result[ok,i,4]=d[ok]**2/(weights[ok]**2).sum(1)
    return np.moveaxis(result,-1,0)


def shape(triples,b):
    if triples.shape[1:]!=(17,3) or not (np.isfinite(triples)&(triples>0)).all():
        raise ValueError('archive')
    f=np.moveaxis(triples,-1,0)
    a,mid,last=f
    x,y=mid/a,last/a
    ok=x<=1
    j=np.tanh((5.25*np.log(x)-np.log(y))/2)
    u=shift(mid,a)
    lower=mid*np.exp(4.25*np.log(x))
    i=np.where(ok,np.maximum(0,shift(lower,last)),0)
    np.testing.assert_allclose(i,np.where(ok,np.maximum(j,0),0),atol=1.e-12,rtol=0.)
    sign,ii,o=relative(f,b[:,:,0])
    sign0,ii0,_=relative(f,b[:,:,1])
    power=x**5.25
    t=np.where(x<1,-x*np.expm1(4.25*np.log(x)),0.)
    z=np.where(x<1,y-power,0.)
    def lag(v):
        return np.concatenate([np.zeros_like(v[:1]),v[:-1]])
    iii,peer,capped,largest,effective=transfer(f,x,power,t,t,z)
    iii0,peer0,*_=transfer(f,x,power,t,lag(t),lag(z))
    flags=np.stack([ok,sign,sign0,peer,peer0,capped,b[:,:,0]>0,b[:,:,1]>0],axis=2).astype('i1')
    data=np.stack([i,ii,iii,j,u,o,ii0,iii0,largest,effective],axis=2)
    if not np.isfinite(data).all() or np.any(effective>16+1.e-10):
        raise ValueError('numeric')
    return flags,data


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def summary(key,names,f,flags,y):
    for i,name in enumerate(names):
        x=flags[:,i]
        a=y[:,i]
        valid=x[:,3]>0
        row=dict(**key,ticker=name,requests=len(x),flag_sha=digest(x),
                 input_sha=digest(f[:,i].astype('<f8')))
        for j,k in enumerate(FLAGS):
            row[k]=(x[:,j]!=0).sum()
        for j,k in enumerate(AXES):
            row[k]=(abs(a[:,j])>EPS).sum()
            if j<3:
                row[k+'_mean']=abs(a[:,j]).mean()
                row[k+'_max']=abs(a[:,j]).max()
        for s,label in [(1,'pos'),(-1,'neg')]:
            row[label]=((x[:,1]==s)&(abs(a[:,1])>EPS)).sum()
        for j,k in [(1,'personal'),(3,'donor')]:
            active=(x[:,j]!=0)&(x[:,j+1]!=0)
            r=1+(j-1)//2
            row[k]=(active&(abs(a[:,r]-a[:,r+5])>EPS)).sum()
        row['saturation']=x[valid,5].mean() if valid.any() else None
        row['effective']=a[valid,-1].mean() if valid.any() else None
        yield row


def checks(key,all_data,ask,past):
    for j,k in enumerate(AXES[:3]):
        active=abs(all_data[:,:,j])>EPS
        def coverage(mask):
            a=active[mask]
            return a.any(1).sum(),a.sum(0).min()
        ns,small=coverage(past)
        now,current=coverage(ask)
        matrix=all_data[ask,:,:8]
        grams=(matrix*matrix[:,:,j,None]).mean((0,1))
        yield dict(**key,signal=k,origins=ns,minimum=small,today=now,live=current,
                   active=int(ns>=22 and small>=2 and current>=1),
                   share=active[ask].mean(),**dict(zip(AXES,grams)))
