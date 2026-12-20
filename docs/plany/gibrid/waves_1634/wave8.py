"""Empirical shrinkage with recipient removed from the reference slope."""
import numpy as np
from .first import forecast,examples
from .mathq import newton
from . import pathdata,clockdata


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    Z,_,D,_,B=x['R2'] if 'R2' in x else pathdata.lag(x['s'],False)
    T,_,S=x['CL'] if 'CL' in x else clockdata.lag(x['s'],False)
    t=(D-np.tanh(1.),Z,B,T,S)[f]
    I=lambda k:(k>1e-10).astype(int)
    if h==1:
        z=d.mean(1,keepdims=True)+.5*u
        s=np.where(I(t),2,I(z))
    elif h==5:
        z=p+.5*u
        s=I(t)+I(u)
    else:
        z=p+.5*v
        s=I(z)+I(t)
    return a,.5*np.tanh(2*z),s


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=map(np.concatenate,zip(*(examples(a,y,h,j,f,design) for a,y in hist)))
        total=lambda t:np.bincount(m,t,minlength=51).reshape(3,17)
        g,hess=total(z*(r-1)),total(z*z*r)
        u,v=g.sum(1,keepdims=True),hess.sum(1,keepdims=True)
        c[0]=np.clip(u.sum()/(17+v.sum()),-1,1)
        c[1:4]=np.clip(u/(17+v),-1,1).ravel()
        prior=np.clip((u-g)/(16+(v-hess)),-1,1)
        c[4:]=newton(m,r,z,np.ones_like(r),51,1.+hess.ravel(),prior.ravel())
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
