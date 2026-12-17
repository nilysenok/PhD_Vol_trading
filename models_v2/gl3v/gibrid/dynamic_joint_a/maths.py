"""Stable small dense calculations, without jitter or scientific truncation."""
import math
import numpy as np


def multiply(a,b):return np.einsum('ij,jk->ik',a,b,optimize=False)


def vector(a,b):return np.einsum('ij,j->i',a,b,optimize=False)


def symmetric(a):return (a+a.T)*.5


def solve_cholesky(chol,rhs):
    return np.linalg.solve(chol.T,np.linalg.solve(chol,rhs))


def propagated(mean,covariance,parameters,steps):
    if not isinstance(steps,int) or steps<0:raise ValueError('A_NONNEGATIVE_CIVIL_STEPS')
    p=parameters.phi;power=p**steps;extra=np.empty(len(p))
    for i,v in enumerate(p):
        r=float(v*v)
        if steps==0:geometric=0.
        elif r==0:geometric=1.
        else:geometric=math.expm1(steps*math.log(r))/math.expm1(math.log(r))
        extra[i]=parameters.innovation[i]*geometric
    return power*mean,symmetric(covariance*power[:,None]*power[None,:]+np.diag(extra))


def point_mean(parameters,mean,covariance,steps):
    """Mean of observed RV, not exp(mean log RV); state uncertainty included."""
    if not isinstance(steps,int) or steps<1:raise ValueError('A_FUTURE_TARGET_REQUIRED')
    m,P=propagated(np.asarray(mean),np.asarray(covariance),parameters,steps)
    H=parameters.loading
    variance=np.einsum('ij,jk,ik->i',H,P,H,optimize=False)
    eta=parameters.alpha+vector(H,m)+variance*.5
    result=np.array([math.exp(float(v)) for v in eta])
    if not np.isfinite(result).all() or (result<=0).any():raise ArithmeticError('A_POINT_MEAN_DOMAIN')
    return result
