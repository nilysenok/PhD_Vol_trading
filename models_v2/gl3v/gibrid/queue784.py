"""K787. Joint influence of matured vertices on issuer slopes."""
import numpy as np
from . import queue783 as prior
from .queue773 import effects

N=17
KEYS=prior.KEYS
LABELS=('F0','L0')+tuple(k+'_'+a for k in KEYS for a in 'FCRPSDZ')
EYE=np.eye(N)
P=EYE-1/N
ONE=np.ones(N)
SMALL=1.e-20


def covariance(u,t,h):
    # All zero-padded moving windows, including windows across quarter gaps.
    index=t-t.min()
    window=h+2
    z=np.zeros((int(index.max())+2*window,u.shape[1]))
    z[index+window]=u-u.mean(axis=0)
    z=z.cumsum(axis=0)
    v=z[window:]-z[:-window]
    return np.einsum('ji,jk->ik',v,v)/window


def incidence(x,y,a,b):
    # Sum over neighbours of (x_j-x_l)(y_j-y_l)' at each vertex.
    x=x-x.mean(0)
    y=y-y.mean(0)
    total=np.einsum('ji,jk->ik',x,y)+len(x)*x[:,:,None]*y[:,None,:]
    diff=(x[a]-x[b])[:,:,None]*(y[a]-y[b])[:,None,:]
    np.subtract.at(total,a,diff)
    np.subtract.at(total,b,diff)
    return total


def system(x,r,a,b):
    n=len(x)
    w=n/(n*(n-1)-2*len(a))
    hi=incidence(x,x,a,b)*P*w
    ag=incidence(x,r,a,b)*P*w
    hessian=hi.sum(0)/2
    mat=ag.sum(0)/2
    grad=mat.sum(axis=1)
    return hessian,grad,mat,hi,ag.sum(axis=2)


def solve(hess,g):
    l=hess.sum(axis=1)
    h0=l.sum()
    if h0<=SMALL:
        return np.zeros(N),0.,np.zeros((N+1,N+1))
    # Rescale the constraint before inversion.
    b=hess+22*EYE
    kkt=np.block([[b,l[:,None]/h0],[l[None,:]/h0,np.zeros((1,1))]])
    inv=np.linalg.inv(kkt)
    v=-np.einsum('ij,j->i',inv[:,:N],g)
    delta=v[:N]
    eta=v[N]/h0
    limit=1.e-9*max(1.,np.max(np.abs(g)))
    assert np.max(np.abs(np.einsum('ij,j->i',b,delta)+l*eta+g))<=limit and abs(np.sum(l*delta))<=limit
    return delta,eta,inv


def influence(x,r0,m,a,b):
    n=len(x)
    hess,g,mat,hi,gi=system(x,r0/m,a,b)
    delta,eta,inv=solve(hess,g)
    h0=hess.sum()
    if h0<=SMALL:
        return hess,g,delta,eta,np.zeros_like(x)
    deg=(n-1)-np.bincount(np.concatenate([a,b]),minlength=n)
    alpha=1/n-deg/(n*(n-1)/2-len(a))
    dh=hi+alpha[:,None,None]*hess
    dg=gi+alpha[:,None]*g-np.einsum('jk,ik->ji',(r0-m)/((22+n)*m),mat)
    dl=dh.sum(axis=2)
    rhs=-np.column_stack((dg+np.einsum('ijk,k->ij',dh,delta)+dl*eta,(np.einsum('ik,k->i',dl,delta))/h0))
    u=np.einsum('jk,ik->ji',rhs,inv[:N])
    return hess,g,delta,eta,u


def positive(t):
    if t< -1.e-12 or not np.isfinite(t):
        raise ValueError('invalid energy')
    return max(0.,t)


def bound(c,d):
    if abs(c)>=.25:
        return 0.
    return min([1.]+[(np.copysign(.25,u)-c)/u for u in d if u])


def coefficients(x,r0,m,a,b,t,h):
    H,g,d,eta,u=influence(x,r0,m,a,b)
    h0=positive(H.sum())
    c=np.clip(-g.sum()/(h0+N*22),-.25,.25) if h0>SMALL else 0.
    noise=covariance(u,t,h)
    T=positive(np.einsum('i,ij,j->',d,H,d))
    norm=positive(np.sum(H*noise.T))
    diag=positive(np.sum(np.diag(H)*np.diag(noise)))
    v=np.roll(d,1)
    if h0>SMALL:
        v-=(np.sum(H.sum(axis=1)*v))/h0
    size=positive(np.einsum('i,ij,j->',v,H,v))
    if min(T,size)>SMALL and h0>SMALL:
        v*=np.sqrt(T/size)
        assert abs(np.einsum('i,ij,j->',v,H,v)-T)<=1.e-10*max(1,T)
        q=bound(c,np.r_[d,v])
        rho=max(0.,1-norm/T)
        rd=max(0.,1-diag/T)
    else:
        v=np.zeros(N)
        q=rho=rd=0.
    info=dict(h0=h0,c=c,eta=eta,T=T,N=norm,ND=diag,q=q,rho=rho,rhoD=rd)
    return info,d,v


def apply(names,state,z,xp,t,h):
    _,(raw,y,a,b),active=state
    original,_,_=prior.apply(names,state,z,xp)
    r0=y/prior.U
    m=(22+y.astype(object).sum(0).astype(float)/prior.U)/(22+len(y)) if active else ONE
    T0=float(np.sum((m-1)**2))
    N0=positive(np.trace(covariance((r0-m)/(22+len(y)),t,h))) if active else 0.
    beta=max(0.,1-N0/T0) if T0>SMALL else 0.
    M=1+beta*(m-1)
    preds={'F0':xp*m,'L0':xp*M}
    np.testing.assert_array_equal(preds['F0'],original['F0'])
    stakes,params,slopes={},[],[]
    for j,k in enumerate(KEYS):
        if active:
            x=raw[...,j]/prior.U
            mu=x.mean(0)
            info,d,v=coefficients(x,r0,m,a,b,t,h)
        else:
            info={name:0. for name in ['h0','c','eta','T','N','ND','q','rho','rhoD']}
            d=v=mu=np.zeros(N)
        params.append(dict(signal=k,**info,T0=T0,N0=N0,beta=beta))
        for i,name in enumerate(names):
            slopes.append(dict(signal=k,ticker=name,mu=mu[i],m=m[i],M=M[i],delta=d[i],v=v[i]))
        centered=np.where(z[...,0]==1,z[...,j+1]/prior.U-mu,0.)
        c,q=info['c'],info['q']
        step=c+q*d*info['rho']
        preds[k+'_F']=original[k+'_F']
        for kind,g in zip('CRPSDZ',(c,c+q*d,c+q*v,step,c+q*d*info['rhoD'],step)):
            w=centered*g
            assert np.max(np.abs(w))<=.5+1.e-12
            key=k+'_'+kind
            stakes[key]=w
            preds[key]=preds['L0' if kind=='Z' else 'F0']/(1+w)
    assert tuple(preds)==LABELS
    return preds,stakes,params,slopes


def price(y,v,level,base,new):
    a=1+base
    b=(new-base)/a
    summary=effects(y,v,level/a,b)
    mask=y>0
    derivative=(new-base)*(1/a-y/level)
    summary['slope']=np.mean(np.where(mask,derivative,0.).sum(0)/mask.sum(0))
    return summary
