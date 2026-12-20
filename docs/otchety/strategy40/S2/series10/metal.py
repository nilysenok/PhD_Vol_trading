"""One update, four code residuals and a past conditional slope per symbol."""
import math
import numpy as np
from .fx import FIRST,LAST

TOL=2.**-26


def clock(calendar,view,lag):
    n=len(calendar)
    ids=np.zeros(n,int)
    age=np.zeros(n,int)
    level=np.zeros(n)
    f=np.full(n,np.nan)
    residual=np.full((n,4),np.nan)
    prior=np.zeros(n)
    latest=None
    previous=0.
    for i,day in enumerate(calendar):
        if i<lag or calendar[i-lag]<FIRST:
            continue
        stamp=calendar[i-lag]
        window=view(stamp)
        prior[i]=previous
        if not window:
            continue
        (a,*old),(b,*new)=window
        assert FIRST<=a<b<stamp<=day<=LAST and all(x>0 for x in old+new)
        assert len(old)==len(new)==5 and (latest is None or latest<=b)
        level[i]=float(new[0])
        age[i]=(day-b).days
        first=b!=latest
        latest=b
        if first and age[i]<=7 and (b-a).days<=7:
            ids[i]=b.toordinal()
            changes=[math.log(float(v/u)) for u,v in zip(old,new)]
            previous=f[i]=changes[0]
            residual[i]=np.array(changes[1:])-previous
    return ids,age,level,f,prior,residual


def fit(f,m,res):
    shape=res.shape+(4,)
    answer=np.full(shape,np.nan)
    for j,row in enumerate(res.T):
        good=np.flatnonzero(np.isfinite(f)&np.isfinite(row)&np.isfinite(m))
        if len(good)<60:
            continue
        idx=np.arange(len(row))
        start=np.searchsorted(good,idx)-60
        ok=(start>=0)&(good[start.clip(min=0)]>=idx-120)
        where=good[start[ok,None]+np.arange(60)]
        y,f0,m0=row[where],f[where],m[where]
        def center(x):
            return x-x.mean(axis=1,keepdims=True)
        def usable(x):
            return (np.ptp(x,axis=1)>0)&(x.std(axis=1)>TOL*np.max(abs(x),axis=1))
        def slope(x,v):
            total=np.sum(x*x,axis=1)
            return np.sum(x*v,axis=1)/np.where(total>0,total,np.nan)
        x=center(f0)
        beta=slope(x,center(y))
        b=slope(x,center(m0))
        a=m0.mean(1)-b*f0.mean(1)
        u=center(m0)-x*b[:,None]
        theta=slope(u,center(y)-x*beta[:,None])
        enough=usable(f0)&usable(m0)&(u.std(axis=1)>TOL*np.max(abs(m0),axis=1))
        beta[~usable(f0)]=np.nan
        answer[idx[ok],j,0]=beta
        answer[idx[ok][enough],j,1:]=np.column_stack([a,b,theta])[enough]
    return answer


def obtain(p,view):
    m=p.market[:,45,3]
    y=p.close[:,:,45]
    r=np.full_like(y,np.nan)
    r[1:]=np.log(y[1:]/y[:-1])-np.log(m[1:]/m[:-1])[:,None]
    p.metal={}
    for lag in (0,1):
        ids,age,level,f,prior,codes=clock(p.calendar.date,view,lag)
        history=fit(f,codes.mean(axis=1),r)
        p.metal[lag]=(ids,age,level,f,prior,codes,history)


def fields(p,i,j,lag):
    ids,age,level,f,prior,codes,history=p.metal[lag]
    beta,a,b,theta=history[i,j]
    present=ids[i]>0
    x=(level[i],f[i] if present else 0.,prior[i],float(age[i]),float(present),
       *(v if math.isfinite(v) else 0. for v in (beta,a,b,theta)))
    if not present or not math.isfinite(theta):
        why='no_update' if not present else 'no_beta' if not math.isfinite(beta) else 'no_partial'
        return (*x,0.),(0.,)*6,why
    diff=codes[i].mean()-(a+b*f[i])
    g=round(float(theta*diff),10)
    band='positive' if g>0 else 'negative' if g<0 else 'zero'
    return (*x,1.),(*codes[i],diff,theta*diff),band
