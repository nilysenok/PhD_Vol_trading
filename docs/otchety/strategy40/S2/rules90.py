"""Frozen or updating empirical scale, with a calendar veto."""
import numpy as np
from k12dev import past
from book import Rule
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def estimate(x,n):
    center=np.nanmedian(x,axis=0)
    s=np.nanmedian(abs(x-center),axis=0)*1.4826
    s[np.isfinite(x).sum(0)<n]=np.nan
    return center,s


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    x=np.where(p.present[:,:,1:3].all(2),np.log(c/ref),np.nan)
    year=p.calendar.year.to_numpy()
    a,b=estimate(x[(year>=2015)&(year<=2016)],250)
    v=np.full_like(x,np.nan)
    for y in range(2017,2022):
        v[year==y]=estimate(x[year==y-1],120)[1]
    m,s=past(x,60,120),past(x,60,120,mad=True)
    ok=(x<0)&(s>0)&(v>0)&(b>0)
    gap=np.r_[0,np.diff(p.calendar.values.astype('datetime64[D]')).astype(int)]
    tests=dict(A=x<a-2*b,B=x<a-2*v,C=(x<m-2*s)&(gap[:,None]<3),D=x<m-2*s)
    return {k:Rule(ref,x,{'A':np.broadcast_to(b,x.shape),'B':v}.get(k,s),
                   ok&z,ok&z,np.full_like(x,np.inf),c,3,9) for k,z in tests.items()}
