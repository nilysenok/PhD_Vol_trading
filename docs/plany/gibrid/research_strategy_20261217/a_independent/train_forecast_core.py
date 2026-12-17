"""Own supplied-array civil STATE9 and predictions; no source or model IO."""
import numpy as np
from .train_predict import law,refilter,advance,receive,forecast


def compare(actual,expected,tolerance=1e-11):
    actual=np.asarray(actual);expected=np.asarray(expected)
    if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('independent forecast shape/finite')
    absolute=np.abs(actual-expected);relative=absolute/np.maximum(np.abs(expected),np.finfo(float).tiny)
    return dict(passed=bool(np.all(absolute<=tolerance) and np.all(relative<=tolerance)),
                max_abs=float(np.max(absolute,initial=0)),max_relative=float(np.max(relative,initial=0)))


def civil(theta,c,pi,past,updates,origins):
    axis=np.asarray(origins)
    if axis.ndim!=1 or axis.dtype.kind!='M' or np.isnat(axis).any() or (axis[1:]<=axis[:-1]).any():
        raise ValueError('independent civil axis')
    axis=axis.astype('datetime64[D]').astype(int)
    model=law(theta,c);mean,p,last=refilter(model,past)
    if len(axis) and axis[0]<=last:raise ValueError('independent STATE9 strict-before')
    if any(updates[j][0]>=updates[j+1][0] for j in range(len(updates)-1)):
        raise ValueError('independent update order')
    if updates and updates[0][0]<=last:raise ValueError('independent update overlaps fit')
    cursor=0;values=[];means=[];covariances=[];bounds=[];days=[]
    for origin in axis:
        origin=int(origin)
        while cursor<len(updates) and updates[cursor][0]<origin:
            day,indices,logs=updates[cursor]
            mean,p=advance(model,mean,p,int(day-last));mean,p=receive(model,mean,p,indices,logs)
            last=int(day);cursor+=1
        mean,p=advance(model,mean,p,int(origin-1-last));last=origin-1
        result=forecast(model,mean,p,last,origin,pi,10000,1e-13,1e-13)
        values.append(result['forecast']);means.append(mean.copy());covariances.append(p.copy())
        bounds.append(result['absolute_tail_bound']);days.append(result['days'])
    n=len(c);d=n+1
    return dict(forecasts=np.asarray(values).reshape(-1,n,3),state_mean=np.asarray(means).reshape(-1,d),
          state_covariance=np.asarray(covariances).reshape(-1,d,d),absolute_tail_bound=np.asarray(bounds).reshape(-1,n,3),
          tail_days=np.asarray(days,int),last_state_day=axis-1)


def pair(result):
    if result['selected'] not in ('FULL','DIAGONAL') or not result['passed']:raise ValueError('independent fitted model required')
    winner='FULL' if result['full']['J']<result['diagonal']['J'] else 'DIAGONAL'
    if result['selected']!=winner:raise ValueError('independent original past-J winner')
    return (np.asarray(result['diagonal']['theta'],float),np.asarray(result[winner.lower()]['theta'],float))


def block(result,c,pi,past,updates,origins):
    theta=pair(result);first=civil(theta[0],c,pi,past,updates,origins)
    second=first if np.array_equal(theta[0],theta[1]) else civil(theta[1],c,pi,past,updates,origins)
    return {key:np.stack((first[key],second[key])) for key in first}
