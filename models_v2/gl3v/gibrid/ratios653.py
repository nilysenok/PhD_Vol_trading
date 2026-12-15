"""K656. Align known responses, keeping the complete issuance panel."""
import numpy as np
from .dual651 import balance,mean,norm,unit,project
from .joint614 import BREAK


def mature(days,raw,names):
    n=len(raw)
    if (days[1:]<=days[:-1]).any() or n>len(days) or np.isinf(raw).any():
        raise ValueError('calendar')
    observed=np.isfinite(raw)
    after=np.full((n,17),n,int)
    for k in range(17):
        ix=np.flatnonzero(observed[:,k])
        after[ix[:-1],k]=ix[1:]
    j=np.flatnonzero(after.max(axis=1)<n)
    y=raw[after[j],np.arange(17)]
    valid=(y>=0.).all(axis=1)&(y>0.).any(axis=1)
    if 'IRAO' in names:
        valid &= days[after[j,names.index('IRAO')]]!=BREAK
    j=j[valid]
    release=after[j].max(axis=1)+1
    picks=np.full(len(days),-1,int)
    keep=release<len(days)
    np.maximum.at(picks,release[keep],j[keep])
    np.maximum.accumulate(picks,out=picks)
    return picks,after


def personal(f1,f22):
    f=f1/mean(f1)
    a=f-mean(f)
    w=unit(a)
    v=mean(a*w)
    raw=np.log(f1/f22)
    y=project(raw,w)
    ready=(norm(a)>1.e-12)&(v>1.e-12)&(norm(raw-mean(raw))>1.e-12)&(norm(y)>1.e-12)
    m=np.where(ready,v/8.,0.)
    tangent=m*unit(y)
    b,eta=balance(f,w,m,unit(y))
    return b,tangent,eta,m,ready


def assemble(days,raw,names,anchors,h):
    n=len(days)
    picks,after=mature(days,raw,names)
    active=picks>=0
    j=picks[active]
    v=after[j]
    if np.any(v<=j[:,None]) or np.any(v>=np.flatnonzero(active)[:,None]):
        raise ValueError('maturity')
    if not all(np.isfinite(arr).all() and (arr>0.).all() for arr in anchors.values()):
        raise ValueError('XP')
    y=raw[v,np.arange(17)]
    orig=anchors[1][j]
    far=anchors[22][j]
    r=y/orig
    avg=mean(r)
    q=r/avg
    f=orig/mean(orig)
    A0=mean(y)/mean(orig)
    kappa=A0/avg-1.
    curr=anchors[h][active]
    old=anchors[h][j]
    prior=old/old.sum(axis=1,keepdims=True)
    current=curr/curr.sum(axis=1,keepdims=True)
    dp=current-prior
    b,e,eta,m,ok=personal(orig,far)
    i,k=np.triu_indices(17,1)
    def channels(z):
        concord=np.sign(orig[:,i]-orig[:,k])*np.sign(z[:,i]-z[:,k])
        return (mean(np.ascontiguousarray(concord)),
                (dp*z).sum(axis=1,keepdims=True),mean(z*b))
    x=channels(q)
    false=channels(np.roll(q,-1,axis=1))
    alt=(mean((q-1.)**2),.5*abs(dp).sum(axis=1,keepdims=True),mean(q*e))
    extra=m*eta*kappa/np.where(ok,norm(f-mean(f)),1.)
    for a0,a1 in [(x[2],alt[2]+extra),(mean((f-1.)*q),kappa),
                  (mean(orig/(1.+b)),mean(orig)),(mean(r*(1.+b)),avg*(1.+x[2]))]:
        np.testing.assert_allclose(a0,a1,atol=1.e-11,rtol=1.e-10)
    data=np.zeros((n,17,62))
    data[active,:,0]=q-1.
    for a in range(3):
        start=26+12*a
        cols=(x[a],false[a],kappa,x[a]*(q-1.),np.log(avg),alt[a])
        data[active,:,start:start+6]=np.stack(np.broadcast_arrays(*cols),axis=2)
        data[active,:,start+6:start+12]=1.
    if not np.isfinite(data).all():
        raise ArithmeticError('features')
    return data,(picks,v,avg,A0,kappa,ok,eta,q,b,orig,far,current,prior)


def cols(j,mode):
    a=26+12*j
    return [a+4,a+2]+{'R':[a,a+3],'L':[a+1,1+j],'E':[],
                        'G':[a],'U':[a+3],'C':[a+5,4+j]}[mode]


def extend(x):
    for j in range(3):
        x[...,1+j]=x[...,27+12*j]*x[...,0]
        x[...,4+j]=x[...,31+12*j]*x[...,0]
    return x


def fit(past,ids,cols,r,w):
    X=past[:,cols]
    center=np.einsum('t,ti->i',w,X)/w.sum()
    z=X-center
    scale=np.sqrt(np.einsum('i,ij,ij->j',w,z,z)/w.sum())
    h=z/scale
    gram=np.einsum('ti,tj,t->ij',h,h,w)+22.*np.eye(len(cols))
    rhs=np.einsum('ti,t->i',h,w*(1.-r))
    theta=np.linalg.solve(gram,rhs)
    err=abs(np.einsum('ij,j->i',gram,theta)-rhs).max()
    if not err<=1.e-10*(1.+abs(rhs).max()):
        raise ArithmeticError('normal equations')
    return center,scale,theta,err
