"""K788. Rolling a terminal variance curve through one personal observation."""
import numpy as np
from . import state592 as old

H=(1,5,22)
PHI=old.PHI
P=PHI**(np.array(H)+1)
TOL=1.e-8
FIELDS='R F Nold Nnew P J down up asym'.split()
COUNTS='disc convex flip dominates interact gamma reverse large violation'.split()


def coeff(x):
    a,b,c=np.moveaxis(x,-1,0)
    u=(a-b)/(P[0]-P[1])
    v=(b-c)/(P[1]-P[2])
    two=(u-v)/(P[0]-P[2])
    one=u-(P[0]+P[1])*two
    return c-P[2]*(one+P[2]*two),one,two


def shifted(x):
    a,b,c=coeff(x)
    w=PHI*P
    return a[...,None]+w*(b[...,None]+w*c[...,None])


def prior(state,q,v):
    l,z,ll,lz,zz=state
    return np.stack([l-q/2,z*PHI,ll+q,lz*PHI,v+(zz-v)*PHI**2])


def curve(state,v):
    l,z,ll,lz,zz=state
    return ((l+ll/2)[...,None]+(z+lz)[...,None]*P+((zz-v)/2)[...,None]*P**2)


def news(s,v,y):
    l,z,ll,lz,zz=s
    a=l+z-v/2
    V=ll+2*lz+zz
    assert (V>=0).all()
    b,C=old.posterior(a,V,y)
    g1=(zz+lz)/np.where(V>0,V,1.)
    g=1.+g1[...,None]*(P-1)
    delta,gamma=b-a,C-V
    n=g*(delta[...,None]+g*gamma[...,None]/2)
    large=(V>0)&(y>=1.5*np.exp(a+V/2))
    return n,(delta*g1)**2,gamma,large,large&(delta+gamma/2<=0)


def verify(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1.e-9)


def measure(before,after,oldpre,va,newpre,vb,y,gap):
    assert (y>0).all() and np.isfinite(y).all()
    a=shifted(before)
    verify(a,curve(oldpre,va))
    b=curve(newpre,vb)
    u=news(oldpre,va,y)[0]
    n,expected,gamma,large,fail=news(newpre,vb,y)
    down=news(newpre,vb,y/2)[0]-n
    up=news(newpre,vb,y*2)[0]-n
    R,F,j,par=a-before,after-before,n-u,b-a
    verify(F,R+par+n)
    verify(F,R+u+(par+j))
    if not gap:
        verify(j,np.zeros_like(j))
        verify(par,np.zeros_like(par))
    x0,x1,x2=coeff(F-R)
    disc=x1*x1-4*x0*x2
    if not gap:
        assert (abs(disc-expected)<=TOL*np.maximum(1.,abs(expected))).all()
    flags=(disc < -TOL,x2>TOL,(np.minimum(F,n)<-TOL)&(np.maximum(F,n)>TOL),
           abs(R)>abs(n)+TOL,abs(j)>TOL,gamma>TOL,(up<-TOL)|(down>TOL),large,fail)
    stats={}
    for key,m in zip(COUNTS,flags):
        stats[key]=(m if m.ndim==3 else np.broadcast_to(m[...,None],F.shape)).sum(0)
    for name,val in zip(FIELDS,(R,F,u,n,par,j,down,up,down+up)):
        stats[name]=(val*val).sum(0)
    stats['RN']=(R*n).sum(0)
    return stats


def select(ix,dates,rv,names,ready,previous):
    if not (ready.all() and previous.all()):
        return ix[:0]
    k=ix[ix>0]
    good=(np.isfinite(rv[k-1])&(rv[k-1]>0)).all(axis=1)
    if 'IRAO' in names:
        good &= dates[k-1]!=old.BREAK
    return k[good]
