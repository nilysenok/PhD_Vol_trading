"""One-dimensional, separable convex log-forecast problems with a box constraint."""
import numpy as np


def newton(m,r,z,w,n,penalty=0.,prior=0.,radius=1.):
    def total(value):
        return np.bincount(m,weights=value,minlength=n)
    def derivative(x):
        v=r*np.exp(-z*x[m])
        return total(w*z*(1.-v))+penalty*(x-prior),total(w*z*z*v)+penalty
    left=np.full(n,-float(radius))
    right=-left
    x=np.broadcast_to(np.asarray(prior,float),(n,)).copy()
    active=total(w*z*z)>0
    low=derivative(left)[0]>=0
    high=derivative(right)[0]<=0
    x[active&low]=-radius
    x[active&high]=radius
    moving=active&~(low|high)
    for it in range(80):
        g,c=derivative(x)
        delta=np.divide(g,c,out=np.zeros(n),where=c>0)
        moving&=(abs(delta)>1e-13)&(right-left>1e-13)
        if not moving.any():
            break
        left=np.where(moving&(g<0),x,left)
        right=np.where(moving&(g>=0),x,right)
        proposal=x-delta
        x=np.where(moving,np.where((proposal>left)&(proposal<right),proposal,.5*(left+right)),x)
    else:
        raise ArithmeticError('root')
    assert np.isfinite(x).all() and (abs(x)<=radius).all()
    return x


def certificate(m,r,z,w,n,radius=1.):
    x=newton(m,r,z,w,n,radius=radius)
    v=r/np.exp(z*x[m])
    upper=np.bincount(m,w*(v-1.-np.log(v)),minlength=n)
    g=np.bincount(m,w*z*(1.-v),minlength=n)
    return upper-x*g-radius*abs(g),upper
