"""K818. Compare completed sessions to a common current indifference level."""
import numpy as np
from .queue814 import describe

BAD=np.datetime64('2015-01-20').astype('i8')
EPS=1.e-12


def boundary(b,x):
    if not (np.isfinite(b).all() and np.isfinite(x).all() and (b>0).all() and (x>0).all()):
        raise ValueError('anchors')
    t=np.log1p((x-b)/b)
    h=np.divide(b*t,-np.expm1(-t),where=b!=x,out=b.copy())
    assert np.all((np.minimum(b,x)*(1-EPS)<=h)&(h<=np.maximum(b,x)*(1+EPS)))
    return h


def history(panel,names,s):
    dates=np.full((len(s),len(names),20),-1,dtype='i8')
    y=np.zeros(dates.shape)
    for j,name in enumerate(names):
        g=panel.loc[panel.ticker==name]
        d=g.date.to_numpy('datetime64[D]')
        if (d[1:]<=d[:-1]).any():
            raise ValueError('axis')
        ix=d.searchsorted(s)[:,None]+np.arange(-20,0)
        live=ix>=0
        dates[:,j][live]=d[ix[live]].astype('i8')
        y[:,j][live]=g.rv.to_numpy(float)[ix[live]]
    valid=np.all((dates>=0)&(y>0)&np.isfinite(y),axis=2)
    for j,name in enumerate(names):
        if name=='IRAO':
            valid[:,j]&=np.all(dates[:,j]!=BAD,axis=1)
    y[~valid]=1.
    match=(dates[:,:,None,:]==dates[:,None,:,:]).all(-1)
    match&=(valid[:,:,None]&valid[:,None,:])&~np.eye(len(names),dtype=bool)
    return dates[:,:,-1],y,valid,match


def group(z):
    mid=z[...,1:-1]
    n=mid.shape[-1]
    m=mid.sum(-1)
    e=((z[...,0]+z[...,-1])*m+m*m-(mid*mid).sum(-1))/n
    return ((z[...,1:]*z[...,:-1]).sum(-1)-e)/8


def jensen(y,h,z):
    a=y.mean(axis=-1)
    result=(a-h)/(a+h)-z.mean(axis=-1)
    assert (result>=-EPS).all()
    return result


def signals(hist,h,stress=True):
    d,y,valid,match=hist
    count=match.sum(-1)
    common=count>=9
    z=(y-h[...,None])/(y+h[...,None])
    m=np.einsum('tij,tjd->tid',match,z)/np.maximum(1,count)[...,None]
    g=y.reshape(*y.shape[:2],4,5)
    w=z.reshape(*g.shape)
    J=jensen(g,h[...,None],w)
    V=group(w)
    def score(j,v,dist):
        u=j[...,3]-j[...,:3].mean(-1)
        p=v.mean(-1)
        market=dist[...,15:].mean(-1)-dist[...,:15].mean(-1)
        return np.stack((u*valid,p*valid,market*common),axis=-1)
    dist=m-z
    base=score(J,V,dist)
    if not stress:
        return base
    other=[]
    for k in range(20):
        q,off=divmod(k,5)
        j,v=J.copy(),V.copy()
        wk=np.delete(w[...,q,:],off,axis=-1)
        j[...,q]=jensen(np.delete(g[...,q,:],off,axis=-1),h,wk)
        v[...,q]=group(wk)
        delta=np.delete(dist,k,axis=-1)
        split=15-int(k<15)
        a=score(j,v,dist)
        a[...,2]=(delta[...,split:].mean(-1)-delta[...,:split].mean(-1))*common
        other.append(a)
    return base,np.stack(other,axis=-1)


def measure(hist,b,x):
    h=boundary(b,x)
    d,_,ok,match=hist
    n=match.sum(-1)
    f=np.zeros(h.shape+(14,),dtype='<i8')
    f[...,0]=d
    f[...,1]=ok.astype(int)+(n>=9)
    f[...,2]=n
    f[...,3]=np.sign(x-b)
    f[...,4]=(b!=x)&(np.abs(np.log(h/x))<.5)
    base,other=signals(hist,h)
    f[...,5::3]=np.sign(base)*(abs(base)>EPS)
    bits=1<<np.arange(20)
    f[...,6::3]=(other>EPS)@bits
    f[...,7::3]=(other<-EPS)@bits
    return f


def summarize(rows):
    stat=rows[:,1]
    info=dict(days=len(stat),cold=(stat==0).sum(),single=(stat==1).sum(),common=(stat==2).sum(),
              donors=rows[:,2].sum(),equal=(rows[:,3]==0).sum(),reachable=rows[:,4].sum(),
              above=(rows[:,3]>0).sum())
    passed=[]
    for key,k in zip('UPM',(5,8,11)):
        s,p,m=rows[:,k:k+3].T
        assert np.all((p&m)==0)
        flags=describe(s,[m!=0,(p|m)!=(1<<20)-1,p!=0])
        for suffix,flag in zip('plus minus stableP stableM flip lost'.split(),flags):
            info[key+suffix]=flag.sum()
        passed.append((stat>=(2 if key=='M' else 1)).sum()>=22 and (s>0).any() and (s<0).any())
    return info,np.array(passed)
