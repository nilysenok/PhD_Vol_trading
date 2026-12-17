"""Own fixed-law filter/point RV and random-target integration; no production IO."""
import math
import numpy as np
from scipy.special import logsumexp
from . import train_ad as ad
from .train_filter import canonical
from .reference import mm


def law(theta,location):
    alpha,phi,q,stationary,h,r=canonical(ad.Node(theta),location)
    return tuple(x.value.copy() for x in (alpha,phi,q,stationary,h,r))


def advance(model,mean,covariance,steps):
    _,phi,q,_,_,_=model
    if not isinstance(steps,int) or steps<0:raise ValueError('independent forward days')
    factor=phi**steps;geometric=[]
    for x in phi:
        if not steps:geometric.append(0.)
        elif x==0:geometric.append(1.)
        else:geometric.append(math.expm1(2*steps*math.log(abs(x)))/math.expm1(2*math.log(abs(x))))
    p=covariance*factor[:,None]*factor[None,:]+np.diag(q*np.array(geometric))
    return factor*mean,(p+p.T)/2


def receive(model,mean,covariance,indices,logs):
    if not len(indices):return mean.copy(),covariance.copy()
    alpha,_,_,_,h,noise=model;h=h[indices];r=noise[np.ix_(indices,indices)]
    cross=mm(covariance,h.T);s=mm(h,cross)+r;factor=np.linalg.cholesky((s+s.T)/2)
    gain=np.linalg.solve(factor.T,np.linalg.solve(factor,cross.T)).T
    residual=logs-alpha[indices]+np.diag(r)/2-mm(h,mean)
    remaining=np.eye(len(mean))-mm(gain,h)
    p=mm(mm(remaining,covariance),remaining.T)+mm(mm(gain,r),gain.T)
    return mean+mm(gain,residual),(p+p.T)/2


def refilter(model,batches):
    mean=np.zeros(len(model[1]));p=np.diag(model[3]);previous=batches[0][0]
    for day,indices,logs in batches:
        mean,p=advance(model,mean,p,int(day-previous));previous=day
        mean,p=receive(model,mean,p,indices,logs)
    return mean,p,int(previous)


def point(model,mean,p,steps):
    m,v=advance(model,mean,p,steps);alpha,_,_,_,h,_=model
    value=np.exp(alpha+mm(h,m)+np.einsum('ij,jk,ik->i',h,v,h,optimize=False)/2)
    if not np.isfinite(value).all() or (value<=0).any():raise ArithmeticError('independent point mean')
    return value


def forecast(model,mean,p,last_day,origin,pi,max_days,absolute,relative):
    if origin<=last_day or pi.shape!=(len(model[0]),7) or not np.isfinite(pi).all():
        raise ValueError('independent query/clock')
    if (pi<0).any() or (pi>1).any() or (pi.sum(axis=1)<=0).any():raise ValueError('independent improper clock')
    alpha,_,_,stationary,h,_=model
    variance_bound=np.einsum('ij,jk,ik->i',abs(h),abs(p),abs(h),optimize=False)+np.sum(h*h*stationary,axis=1)
    bound=np.exp(alpha+np.sum(abs(h*mean),axis=1)+variance_bound/2)
    if not np.isfinite(bound).all():raise ArithmeticError('independent unrepresentable bound')
    counts=np.full((len(alpha),22),-np.inf);counts[:,0]=0.;total=np.zeros((len(alpha),3))
    horizons=(1,5,22)
    for elapsed in range(1,max_days+1):
        day=origin+elapsed;probability=pi[:,(day+3)%7]
        yes=np.full(len(alpha),-np.inf);no=yes.copy()
        yes[probability>0]=np.log(probability[probability>0]);no[probability<1]=np.log1p(-probability[probability<1])
        weights=np.exp(counts[:,np.array(horizons)-1]+yes[:,None])
        total+=weights*point(model,mean,p,int(day-last_day))[:,None]
        arrivals=np.c_[np.full(len(alpha),-np.inf),counts[:,:-1]+yes[:,None]]
        counts=np.logaddexp(counts+no[:,None],arrivals)
        tails=np.column_stack([np.exp(logsumexp(counts[:,:horizon],axis=1)) for horizon in horizons])
        error=bound[:,None]*tails
        if np.all(error<=absolute) and np.all(error<=relative*total):
            return dict(forecast=total,absolute_tail_bound=error,days=elapsed,last_state_day=last_day,origin=origin)
    raise ArithmeticError('independent forecast tail cap')
