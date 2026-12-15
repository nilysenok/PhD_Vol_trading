"""K724. Internal XP coordinates and donor deletion analysis."""
import numpy as np
from .queue720 import centers,digest,shape as base,EPS

AXES='A B C H J U B0 L R'.split()
FLAGS='ready ready0 peer complete flip activeA activeB activeC'.split()
FIELDS='k a b A H J U B B0 L R l r C III low high change'.split()


def background(k,level):
    return np.tanh((k-np.log(np.where(level>0,level,np.exp(k))))/2)*(level>0)


def invert(triples):
    f=np.log(triples)
    u=np.exp(-.2*np.array([0.,4.,21.]))
    x,y=u[1:]
    d=(f[:,:,0,None]-f[:,:,1:])/(1-u[1:])
    b=(d[:,:,0]-d[:,:,1])/(x-y)
    a=d[:,:,0]-(1+x)*b
    k=f[:,:,0]-a-b
    np.testing.assert_allclose(k[...,None]+a[...,None]*u+b[...,None]*u**2,f,atol=1.e-11,rtol=0.)
    return k,a,b


def balanced(A):
    r,l,h=np.empty((3,*A.shape))
    for i in range(17):
        cols=A[:,np.arange(17)!=i]
        total=cols.sum(1)
        r[:,i]=total/16
        l[:,i]=(total-cols.max(1))/15
        h[:,i]=(total-cols.min(1))/15
        deletions=np.stack([cols[:,np.arange(16)!=j].mean(1) for j in range(16)],axis=1)
        np.testing.assert_allclose([deletions.min(1),deletions.max(1),deletions.mean(1)],
                                   [l[:,i],h[:,i],r[:,i]],rtol=0.,atol=1.e-11)
        if (abs(deletions-r[:,i,None])>1/8+1.e-11).any():
            raise ValueError('influence')
    c=np.clip(0.,l,h)
    if np.any((abs(c)>abs(r)+1.e-11)|((c*r<0)&(abs(c)>EPS))):
        raise ValueError('balance')
    return r,l,h,c


def remove(triples,peer,iii):
    a,m,b=np.moveaxis(triples,-1,0)
    x=m/a
    y=b/a
    lower=x**5.25
    t=np.where(x<1,-x*np.expm1(4.25*np.log(x)),0.)
    z=np.where(x<1,y-lower,0.)
    complete=peer.astype(bool)
    low,high,change=np.zeros((3,*x.shape))
    for i in range(17):
        cols=np.flatnonzero(np.arange(17)!=i)
        own=np.clip(b[:,i],a[:,i]*lower[:,i],m[:,i])
        offset=(own-b[:,i])/(own+b[:,i])
        def subset(take):
            d=(t[:,take]**2).sum(1)
            n=(t[:,take]*z[:,take]).sum(1)
            ok=(d>1.e-14)&(x[:,i]<1)
            q=np.clip(np.divide(n,d,out=np.zeros_like(n),where=ok),0,1)
            g=a[:,i]*(lower[:,i]+t[:,i]*q)
            return ok,np.where(ok,(g-b[:,i])/(g+b[:,i])-offset,0.)
        ok,ref=subset(cols)
        np.testing.assert_array_equal(ok,peer[:,i])
        np.testing.assert_allclose(ref,iii[:,i],rtol=0.,atol=1.e-11)
        group=[]
        for j in cols:
            ok,act=subset(cols[cols!=j])
            complete[:,i]&=ok
            group.append(act)
        valid=complete[:,i]
        low[valid,i]=np.min(group,axis=0)[valid]
        high[valid,i]=np.max(group,axis=0)[valid]
        change[valid,i]=np.max(np.abs(np.stack(group)-ref),axis=0)[valid]
    flip=complete&(((iii>EPS)&(low<=EPS))|((iii<-EPS)&(high>=-EPS)))
    return complete,flip,low,high,change


def shape(triples,centers):
    flags,old=base(triples,centers)
    k,a,b=invert(triples)
    A,H=np.tanh(a/2),np.tanh(b/2)
    J,U=old[:,:,3],old[:,:,4]
    m,m0=centers[:,:,0],centers[:,:,1]
    B,B0=background(k,m),background(k,m0)
    both=(m>0)&(m0>0)
    L=np.zeros_like(m)
    L[both]=np.tanh((np.log(m[both])-np.log(m0[both]))/2)
    ok=both&(abs(B)<.99)&(abs(B0)<.99)
    np.testing.assert_allclose(2*(np.arctanh(B[ok])-np.arctanh(B0[ok])),
                               np.log(m0[ok])-np.log(m[ok]),rtol=0.,atol=1.e-11)
    R,l,r,C=balanced(A)
    peer,iii=flags[:,:,3],old[:,:,2]
    complete,flip,low,high,change=remove(triples,peer,iii)
    result=np.stack([m>0,m0>0,peer,complete,flip,abs(A)>EPS,abs(B)>EPS,abs(C)>EPS],axis=2).astype('i1')
    data=np.stack([k,a,b,A,H,J,U,B,B0,L,R,l,r,C,iii,low,high,change],axis=2)
    if not np.isfinite(data).all():
        raise ValueError('numeric')
    return result,data


def summary(key,names,f,flags,y):
    for i,name in enumerate(names):
        x=flags[:,i]
        a=dict(zip(FIELDS,y[:,i].T))
        row=dict(**key,ticker=name,requests=len(x),flag_sha=digest(x),
                 input_sha=digest(f[:,i].astype('<f8')))
        row.update(zip(FLAGS,x.sum(0)))
        for k in ('H','R','III'):
            row[k]=(abs(a[k])>EPS).sum()
        ok=x[:,3]>0
        row.update(valid=(ok&(abs(a['III'])>EPS)).sum(),
                   opposite=((abs(a['B'])>EPS)&(abs(a['B0'])>EPS)&(a['B']*a['B0']<0)).sum(),
                   fragile=((abs(a['R'])>EPS)&(abs(a['C'])<=EPS)).sum(),
                   maximum=a['change'][ok].max() if ok.any() else None,
                   average=a['change'][ok].mean() if ok.any() else None)
        for k in 'ABC':
            row[k+'_mean']=abs(a[k]).mean()
            row[k+'_max']=abs(a[k]).max()
        yield row


def checks(key,all_data,ask,past):
    matrix=all_data[:,:,[FIELDS.index(k) for k in AXES]]
    for j,k in enumerate(AXES[:3]):
        active=abs(matrix[:,:,j])>EPS
        def coverage(mask):
            a=active[mask]
            return a.any(1).sum(),a.sum(0).min()
        ns,small=coverage(past)
        now,current=coverage(ask)
        grams=(matrix[ask]*matrix[ask,:,j,None]).mean((0,1))
        yield dict(**key,signal=k,origins=ns,minimum=small,today=now,live=current,
                   active=int(ns>=22 and small>=2 and current>=1),
                   share=active[ask].mean(),**dict(zip(AXES,grams)))
