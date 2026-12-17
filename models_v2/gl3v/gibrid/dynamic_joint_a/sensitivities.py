"""Original canonical-coordinate parameter derivatives, not finite differences."""
import numpy as np
from .parameters import decode,readonly


def decode_with_derivatives(theta,location):
    par=decode(theta,location);m=len(par.alpha);d=len(par.theta);p=m+1
    alpha=np.zeros((d,m));H=np.zeros((d,m,p));phi=np.zeros((d,p));C=np.zeros((d,p))
    R=np.zeros((d,m,m));L=np.zeros((m,m));pos=4*m+1
    for i in range(m):
        alpha[i,i]=1.;H[m+i,i,0]=1.
    for j in range(p):phi[2*m+j,j]=1-par.phi[j]**2
    for i in range(m):
        C[2*m+i+1,i+1]=2*par.phi[i+1]*par.stationary[i+1]
        C[3*m+1+i,i+1]=par.stationary[i+1]
        for j in range(i+1):
            L[i,j]=np.exp(par.theta[pos]) if i==j else par.theta[pos];pos+=1
    pos=4*m+1
    for i in range(m):
        for j in range(i+1):
            value=L[i,j] if i==j else 1.
            R[pos,i,:]+=value*L[:,j];R[pos,:,i]+=value*L[:,j];pos+=1
    return par,dict(alpha=readonly(alpha),H=readonly(H),phi=readonly(phi),
                    stationary=readonly(C),R=readonly(R))


def propagate(par,derivative,mean,P,dm,dP,steps):
    """Civil-time semigroup with analytic derivative of stationary Q_n."""
    if steps<0:raise ValueError('A_NONCAUSAL_RECEIPT')
    if not steps:return mean,P,dm,dP
    f=par.phi**steps
    df=steps*(par.phi**(steps-1))[None,:]*derivative['phi']
    missing=np.array([1. if v==0 else -np.expm1(2*steps*np.log(abs(v))) for v in par.phi])
    extra=par.stationary*missing
    de=derivative['stationary']*missing[None,:]-2*par.stationary[None,:]*f[None,:]*df
    updated=P*f[:,None]*f[None,:]+np.diag(extra)
    updated_d=dP*f[None,:,None]*f[None,None,:]+P[None,:,:]*(df[:,:,None]*f[None,None,:]+f[None,:,None]*df[:,None,:])
    for j in range(len(f)):updated_d[:,j,j]+=de[:,j]
    return f*mean,(updated+updated.T)*.5,df*mean[None,:]+f[None,:]*dm,(updated_d+updated_d.transpose(0,2,1))*.5
