"""Stable canonical coefficient increments, not differences of rounded totals."""
import math
import numpy as np
from .maths import multiply
from .parameters import decode


def increments(reference,location,theta):
    trial=decode(theta,location);r=reference.theta;delta=np.asarray(theta,float)-r;m=len(location)
    dh=np.zeros_like(reference.loading);dh[:,0]=delta[m:2*m]
    dk=delta[2*m:3*m+1];v=np.tanh(dk)
    dp=(1-reference.phi**2)*v/(1+reference.phi*v)
    dc=np.zeros(m+1)
    for i in range(m):
        den=1-reference.phi[i+1]**2
        change=-(2*reference.phi[i+1]*dp[i+1]+dp[i+1]**2)/den
        dc[i+1]=reference.stationary[i+1]*(math.expm1(float(delta[3*m+1+i]))-change)/(1+change)
    L=np.zeros((m,m));dL=L.copy();position=4*m+1
    for i in range(m):
        for j in range(i+1):
            L[i,j]=math.exp(float(r[position])) if i==j else r[position]
            dL[i,j]=L[i,j]*math.expm1(float(delta[position])) if i==j else delta[position]
            position+=1
    dR=multiply(dL,L.T)+multiply(L,dL.T)+multiply(dL,dL.T)
    return trial,delta,dict(alpha=delta[:m],H=dh,phi=dp,C=dc,R=dR)


def power_difference(a,da,n):
    if n==0:return np.zeros_like(a)
    return np.array([float(d)*math.fsum(float((v+d)**k*v**(n-1-k)) for k in range(n)) for v,d in zip(a,da)])


def propagate_delta(par,D,row,dm,dP):
    n=row['steps']
    if not n:return dm,dP
    f=par.phi**n;df=power_difference(par.phi,D['phi'],n)
    missing=np.array([1. if x==0 else -math.expm1(2*n*math.log(abs(x))) for x in par.phi])
    dq=D['C']*missing-(par.stationary+D['C'])*(2*f*df+df*df)
    trialP=row['old_P']+dP
    updated=(dP*f[:,None]*f[None,:]+trialP*df[:,None]*f[None,:]
        +trialP*f[:,None]*df[None,:]+trialP*df[:,None]*df[None,:]+np.diag(dq))
    return f*dm+df*(row['old_mean']+dm),(updated+updated.T)*.5
