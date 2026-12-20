"""An observable innovation and a slope estimated on strictly earlier sessions."""
from datetime import date
import math
import numpy as np

FIRST=date(2015,1,1)
LAST=date(2021,12,30)


def updates(calendar,view,lag):
    assert lag in (0,1)
    source=np.zeros(len(calendar),int)
    age=np.zeros(len(calendar),int)
    change=np.full(len(calendar),np.nan)
    last=None
    for i,day in enumerate(calendar):
        assert day<=LAST and (i==0 or calendar[i-1]<day)
        if i<lag or calendar[i-lag]<FIRST:
            continue
        time=calendar[i-lag]
        window=view(time)
        if not window:
            continue
        (a,x),(b,y)=window
        assert FIRST<=a<b<time<=day and x>0 and y>0 and (last is None or b>=last)
        new=b!=last
        last=b
        if new and (day-b).days<=7 and (b-a).days<=7:
            source[i]=b.toordinal()
            age[i]=(day-b).days
            change[i]=math.log(float(y/x))
    return source,age,change


def slopes(values,f):
    out=np.full_like(values,np.nan,dtype=float)
    dates=np.arange(len(values))
    for j,r in enumerate(values.T):
        valid=np.flatnonzero(np.isfinite(r)&np.isfinite(f))
        if len(valid)<60:
            continue
        left=np.searchsorted(valid,dates)-60
        use=(left>=0)&(valid[left.clip(min=0)]>=dates-120)
        windows=valid[left[use,None]+np.arange(60)]
        x,y=f[windows],r[windows]
        centered=x-x.mean(1,keepdims=True)
        den=(centered**2).sum(1)
        good=(np.ptp(x,axis=1)>0)&(den>0)
        num=(centered*(y-y.mean(1,keepdims=True))).sum(1)
        out[dates[use][good],j]=num[good]/den[good]
    return out


def obtain(p,view):
    dates=p.calendar.date
    m=p.market[:,45,3]
    y=p.close[:,:,45]
    r=np.full_like(y,np.nan)
    r[1:]=np.log(y[1:]/y[:-1])-np.log(m[1:]/m[:-1])[:,None]
    p.fx={}
    for lag in (0,1):
        ids,age,f=updates(dates,view,lag)
        p.fx[lag]=(ids,age,f,slopes(r,f))


def category(z,f,beta):
    if not math.isfinite(f):
        return 'no_update',False
    if not math.isfinite(beta):
        return 'no_beta',False
    g=round(float(f*beta),10)
    z=round(float(z),10)
    return ('support' if g>0 else 'partial' if g>z else 'full'),g<0


def features(p,i,j,lag):
    ids,age,f,beta=p.fx[lag]
    if not ids[i] or not np.isfinite(beta[i,j]):
        return (0.,0.,0.,0.,0.)
    return (1.,f[i],beta[i,j],f[i]*beta[i,j],float(age[i]))
