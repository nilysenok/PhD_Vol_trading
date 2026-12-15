"""Two constraints on the 17 forecasts of a date. K654."""
import numpy as np


def mean(x):
    return x.mean(axis=1,keepdims=True)


def norm(x):
    return abs(x).max(axis=1,keepdims=True)


def unit(x):
    return x/np.where(norm(x)>1.e-12,norm(x),1.)


def rms(x):
    return np.sqrt(mean(x*x))


def project(x,w):
    z=x-mean(x)
    return z-w*mean(z*w)/np.where(mean(w*w)>0.,mean(w*w),1.)


def coordinates(xp,x,active):
    if not (np.isfinite(xp)&(xp>0)&np.isfinite(x)).all():
        raise ValueError('input')
    f=xp/mean(xp)
    a=f-mean(f)
    w=unit(a)
    v=mean(a*w)
    raw=x-mean(x)
    direct=project(x,w)
    shifted=project(np.roll(x,-1,axis=1),w)
    valid=active[:,None] & (v>1.e-12)
    for arr in (a,raw,direct,shifted):
        valid &= norm(arr)>1.e-12
    m=np.where(valid,v/8.,0.)
    return f,w,v,m,unit(direct),unit(shifted),unit(raw)


def balance(f,w,m,z):
    def residual(eta):
        p=z+eta*w
        return 8.*eta-mean(f*p*p/(1.+m*p))
    lo=np.zeros_like(m)
    hi=np.where((norm(z)>0.)&(m>0.),1.,0.)
    if np.any(residual(lo)>0.) or np.any(residual(hi)[m>0.]<0.):
        raise ArithmeticError('root bracket')
    for _ in range(64):
        mid=(lo+hi)*.5
        right=residual(mid)>=0.
        hi=np.where(right,mid,hi)
        lo=np.where(right,lo,mid)
    eta=(lo+hi)*.5
    b=m*(z+eta*w)
    err=np.maximum(abs(mean(b)),abs(mean(f/(1.+b))-1.))
    if (np.any(abs(b)>.25+1.e-12) or np.any(err>1.e-10)
            or np.any(abs(residual(eta)[m>0.])>1.e-10)):
        raise ArithmeticError('constraints')
    return b,eta


def steps(coords,theta):
    f,w,v,m,u,l,c=coords
    tr,tl,tc=theta
    r,eta=balance(f,w,m,tr*u)
    left,_=balance(f,w,m,tl*l)
    e=m*(tr*u)
    g=np.where(norm(e)>0.,(1.+e)*mean(f/(1.+e))-1.,0.)
    matched=e*(rms(r)/np.where(rms(e)>0.,rms(e),1.))
    b=np.stack((r,left,e,g,matched,m*(tc*c)),axis=-1)
    if not np.all(np.isfinite(b)&(b> -1.)):
        raise ArithmeticError('steps')
    return b,eta[:,0]


def fit(x,r,weight):
    def grad(t):
        return np.sum(weight*x*(r-1./(1.+t*x)))+22.*t
    lo,hi=-1.,1.
    if grad(lo)>=0.:
        theta=lo
    elif grad(hi)<=0.:
        theta=hi
    elif grad(0.)==0.:
        theta=0.
    else:
        for _ in range(64):
            mid=(lo+hi)*.5
            if grad(mid)>=0.:
                hi=mid
            else:
                lo=mid
        theta=(lo+hi)*.5
    kkt=abs(theta-np.clip(theta-grad(theta),-1.,1.))
    if not kkt<=1.e-10*(1.+np.sum(weight*abs(x*r))):
        raise ArithmeticError('KKT')
    return theta,kkt
