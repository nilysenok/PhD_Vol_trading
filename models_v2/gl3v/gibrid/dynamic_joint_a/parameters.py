"""Canonical dimensionless A_ESTIMATION coordinates; no fitting or source IO."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Parameters:
    theta: np.ndarray
    alpha: np.ndarray
    loading: np.ndarray
    phi: np.ndarray
    innovation: np.ndarray
    measurement: np.ndarray
    stationary: np.ndarray


def dimension(names):
    if not isinstance(names,int) or names<1:raise ValueError('A_NAME_COUNT')
    return 4*names+1+names*(names+1)//2


def null_embedding(theta,names):
    out=np.asarray(theta,float).copy()
    if out.shape!=(dimension(names),):raise ValueError('A_COORDINATE_SHAPE')
    out[names:2*names]=0.;out[2*names]=0.
    return out


def readonly(a):
    a=np.asarray(a,float).copy();a.setflags(write=False);return a


def decode(theta,location):
    c=np.asarray(location,float);m=len(c);t=np.asarray(theta,float)
    if c.shape!=(m,) or t.shape!=(dimension(m),) or not np.isfinite(c).all() or not np.isfinite(t).all():
        raise ValueError('A_FINITE_CANONICAL_COORDINATES')
    phi=np.array([math.tanh(float(v)) for v in t[2*m:3*m+1]])
    if (abs(phi)>=1).any():raise ArithmeticError('A_UNREPRESENTABLE_STABLE_TRANSITION')
    q=np.array([1-phi[0]**2,*[math.exp(float(v)) for v in t[3*m+1:4*m+1]]])
    L=np.zeros((m,m));pos=4*m+1
    for i in range(m):
        for j in range(i+1):
            L[i,j]=math.exp(float(t[pos])) if i==j else t[pos];pos+=1
    R=np.einsum('ik,jk->ij',L,L,optimize=False)
    H=np.column_stack((t[m:2*m],np.eye(m)))
    stationary=q/(1-phi*phi)
    if not all(np.isfinite(a).all() for a in (q,R,H,stationary)) or (q<=0).any():
        raise ArithmeticError('A_UNREPRESENTABLE_PARAMETER')
    np.linalg.cholesky(R)
    return Parameters(*map(readonly,(t,c+t[:m],H,phi,q,R,stationary)))
