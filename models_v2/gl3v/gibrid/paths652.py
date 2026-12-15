"""K655. Three steps at a fixed origin with the next state observed."""
import numpy as np


def links(a):
    n=len(a)
    i=np.arange(n)[:,None]
    j=np.where(~np.eye(n,dtype=bool))[1].reshape(n,n-1)
    alpha=np.diag(a)[:,None]
    b,c=a[i,j],a[j,i]
    diag=np.diag(a)[j]
    q=a[j[:,:,None],j[:,None,:]]
    off=q.copy()
    off[:,np.arange(n-1),np.arange(n-1)]=0.
    past=np.einsum('ij,ijk->ik',b,off)
    twice=np.einsum('ijk,ikl->ijl',off,off)
    loop=twice[:,np.arange(n-1),np.arange(n-1)].copy()
    twice[:,np.arange(n-1),np.arange(n-1)]=0.
    fake=np.broadcast_to(b[:,:,None],twice.shape).copy()
    for col in range(n-1):
        ids=np.flatnonzero(np.arange(n-1)!=col)
        fake[:,ids,col]=b[:,np.roll(ids,-1)]
    roll=np.roll(diag,-1,axis=1)
    line=np.einsum('ij,ijk->ik',b,q)
    s=np.stack((alpha**2*b,(alpha+diag)*b,(alpha+diag)*b*diag,
                (alpha+roll)*b*roll,b))
    v=np.stack((alpha*past+past*diag+np.einsum('ij,ijk->ik',b*diag,off),
                past,np.einsum('ij,ijk->ik',b,twice),
                np.einsum('ijk,ijk->ik',fake,twice),b*loop))
    return j,s,v,np.stack((alpha*b*c,line,line*c))


def build(a,x,y,mask):
    j,s,v,t=links(a)
    old,now,m=x[:,j],y[:,j],mask[:,j]
    def dot(l,r):
        return np.ascontiguousarray(r*l).sum(axis=2)
    out=np.zeros((*x.shape,62))
    out[:,:,:3]=np.stack((x,y,np.broadcast_to(y.mean(axis=1,keepdims=True),x.shape)),axis=2)
    for k,matrix in enumerate([s,v,None]):
        if k<2:
            short,cont,long,fake,other=[dot(row,now if i==1 else old)
                                        for i,row in enumerate(matrix)]
        else:
            short=x*dot(t[0],m)
            cont=dot(t[1],m*now)
            long=x*dot(t[2],m)
            fake=x*dot(t[2],np.roll(m,-1,axis=2))
            other=x*t[2].sum(axis=1)
        ix=26+12*k
        avg=np.broadcast_to(long.mean(axis=1,keepdims=True),long.shape)
        out[:,:,3+k]=short
        out[:,:,ix:ix+6]=np.stack((long,fake,cont,avg,long-avg,other),axis=2)
        out[:,:,ix+6:ix+12]=1.
    if not np.isfinite(out).all():
        raise ValueError('features')
    return out


def fit(past,ids,cols,r,w):
    X=past[:,cols]
    n=np.bincount(ids,minlength=17)
    mu=np.stack([np.bincount(ids,weights=x,minlength=17)/n for x in X.T],axis=1)
    z=X-mu[ids]
    scale=np.sqrt(np.einsum('i,ij,ij->j',w,z,z)/w.sum())
    h=z/scale
    gram=np.einsum('ti,tj,t->ij',h,h,w)+22.*np.eye(len(cols))
    rhs=np.einsum('ti,t->i',h,w*(1.-r))
    theta=np.linalg.solve(gram,rhs)
    err=abs(np.einsum('ij,j->i',gram,theta)-rhs).max()
    if not err<=1.e-10*(1.+abs(rhs).max()):
        raise ArithmeticError('normal equations')
    return mu,scale,theta,err
