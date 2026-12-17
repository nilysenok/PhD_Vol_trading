"""Synthetic-only diagonal-state log means and uniform point-mark tail bound."""
import math
import numpy as np
from .maths import propagated,vector


def posterior(parameters,mean,covariance):
    p=len(parameters.phi);m=np.asarray(mean,float);P=np.asarray(covariance,float)
    if m.shape!=(p,) or P.shape!=(p,p) or not np.isfinite(m).all() or not np.isfinite(P).all():
        raise ValueError('A_ARRIVAL_POSTERIOR_SHAPE')
    if not np.array_equal(P,P.T) or (np.diag(P)<0).any() or np.linalg.eigvalsh(P).min()<0:
        raise ArithmeticError('A_ARRIVAL_POSTERIOR_NOT_REPRESENTED_PSD')
    if (abs(parameters.phi)>=1).any() or (parameters.stationary<0).any():
        raise ValueError('A_ARRIVAL_DIAGONAL_STABLE_LAW')
    return m,P


def log_point_mean(parameters,mean,covariance,steps):
    """No exponentiation: rare-arrival products may remain representable."""
    if type(steps) is not int or steps<1:raise ValueError('A_ARRIVAL_FUTURE_POINT')
    m,P=propagated(mean,covariance,parameters,steps);H=parameters.loading
    result=parameters.alpha+vector(H,m)+.5*np.einsum('ij,jk,ik->i',H,P,H,optimize=False)
    if not np.isfinite(result).all():raise ArithmeticError('A_ARRIVAL_LOG_MEAN_UNREPRESENTABLE')
    return result


def log_mean_sup(parameters,mean,covariance):
    """For every civil n>=0; diagonal dynamics, PSD P, fixed theta only."""
    mean,covariance=posterior(parameters,mean,covariance);H=parameters.loading
    result=[]
    for alpha,row in zip(parameters.alpha,H):
        location=math.fsum(abs(float(h*m)) for h,m in zip(row,mean))
        posterior_bound=math.fsum(abs(float(h))*math.sqrt(float(v)) for h,v in zip(row,np.diag(covariance)))**2
        innovation_bound=math.fsum(float(h*h*v) for h,v in zip(row,parameters.stationary))
        result.append(float(alpha)+location+.5*(posterior_bound+innovation_bound))
    result=np.asarray(result)
    if not np.isfinite(result).all():raise ArithmeticError('A_ARRIVAL_SUP_BOUND_UNREPRESENTABLE')
    return result
