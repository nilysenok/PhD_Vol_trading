"""Fixed K5 natural cubic H6 basis, exact own-past weighted-left quantiles."""
from fractions import Fraction
import math
import numpy as np


def knots(x, numerator, denominator):
    x=np.asarray(x,float)
    weights=[Fraction(str(a))/Fraction(str(b)) for a,b in zip(numerator,denominator)]
    if x.ndim!=1 or len(x)!=len(weights) or not len(x) or not np.isfinite(x).all() or any(w<=0 for w in weights):
        raise ValueError('841_DEEP_RICH_CDF_SCHEMA')
    order=np.argsort(x,kind='stable');total=sum(weights,Fraction());interior=[]
    for j in range(1,6):
        running=Fraction();target=total*Fraction(j,6)
        for i in order:
            running+=weights[i]
            if running>=target: interior.append(x[i]);break
    return np.array([min(x),*interior,max(x)])


def basis(x,k,derivative=0):
    x,k=np.asarray(x,float),np.asarray(k,float)
    if x.ndim!=1 or k.shape!=(7,) or not np.isfinite(x).all() or not np.isfinite(k).all():
        raise ValueError('841_DEEP_RICH_BASIS_SCHEMA')
    if not (np.diff(k)>0).all() or derivative not in (0,1,2):
        raise ValueError('841_DEEP_RICH_KNOTS_OR_DERIVATIVE')
    span=k[-1]-k[0]
    def inside(t,order):
        def d(j):
            left,right=np.maximum(t-k[j],0.),np.maximum(t-k[-1],0.)
            if order==0:return (left**3-right**3)/(k[-1]-k[j])
            if order==1:return 3*(left**2-right**2)/(k[-1]-k[j])
            return 6*(left-right)/(k[-1]-k[j])
        linear=t if order==0 else np.ones(len(t)) if order==1 else np.zeros(len(t))
        return np.column_stack((linear,*[(d(j)-d(5))/span**2 for j in range(5)]))
    clipped=np.clip(x,k[0],k[-1]);out=inside(clipped,derivative)
    for endpoint,mask in ((k[0],x<k[0]),(k[-1],x>k[-1])):
        if not mask.any():continue
        if derivative==0:
            value,slope=inside(np.array([endpoint]),0)[0],inside(np.array([endpoint]),1)[0]
            out[mask]=value+(x[mask]-endpoint)[:,None]*slope
        elif derivative==1:out[mask]=inside(np.array([endpoint]),1)[0]
        else:out[mask]=0.
    if not np.isfinite(out).all():raise ArithmeticError('841_DEEP_RICH_NONFINITE_BASIS')
    return out


def centered_block(x,c,k,mean):
    p=basis(x,k)-mean
    if np.asarray(c).shape!=(len(p),4):raise ValueError('841_DEEP_RICH_CALENDAR_SCHEMA')
    return np.column_stack((p,np.einsum('ni,nj->nij',c,p,optimize=False).reshape(len(p),24)))


def center(x,k,numerator,denominator):
    w=[Fraction(str(a))/Fraction(str(b)) for a,b in zip(numerator,denominator)]
    total=sum(w,Fraction());prob=np.array([float(v/total) for v in w]);values=basis(x,k)
    return np.array([math.fsum(prob*values[:,j]) for j in range(6)])
