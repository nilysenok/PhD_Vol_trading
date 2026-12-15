"""K783. Delayed responses of a single maturity, in exact units."""
from fractions import Fraction
import numpy as np
from .queue759 import UNIT,BROKEN


def receipts(dates,names,rv,xp,h):
    z=np.zeros((*rv.shape,2),dtype='<i8')
    for i,name in enumerate(names):
        rows=np.flatnonzero(np.isfinite(rv[:,i]))
        for u,t in zip(rows,rows[h:]):
            if rv[t,i]<=0 or (name=='IRAO' and dates[t]==BROKEN):
                continue
            if not np.isfinite(xp[u,i]) or xp[u,i]<=0 or dates[u]>=dates[t]:
                raise ValueError('origin')
            r=Fraction(float(rv[t,i]))/Fraction(float(xp[u,i]))
            z[t,i]=int(u)+1,round(UNIT*r)-UNIT
    return z


def eligible(z,s,h):
    complete=(z[:,:,0]>0).all(axis=1)
    t=s+h
    t=t[t<=s[-1]]
    a=t[(z[t,:,0]==(t-h+1)[:,None]).all(axis=1)]
    def past(pos,k):
        d=pos-k*(h+1)
        return pos[(d>=0)&complete[d.clip(min=0)]]
    b=past(a,1)
    c=past(past(b,2),3)
    return a,b,c


def components(x,y):
    # Return numerators on the common 17**2 * UNIT**2 scale.
    a,b=x.tolist(),y.tolist()
    p=sum(a)*sum(b)
    d=len(a)*sum(u*v for u,v in zip(a,b))
    return p,d-p,d


def sums(z,h,at,k):
    total=[0,0,0]
    for t in at:
        w=t-k*(h+1)
        assert w>=0 and z[[w,t],:,0].min()>0
        total=[a+b for a,b in zip(total,components(z[t,:,1],z[w,:,1]))]
    assert total[0]+total[1]==total[2]
    return total


def senior(direction,old,n):
    x,y,z=old
    if direction=='D':
        return int(n>0 and y>z>=0)
    return int(n>0 and x>=y>=z>=0 and y**3<=x*z*z)


def flags(direction,old,n,b,c,u,v,w):
    x,y,z=old
    shape=senior(direction,old,n)
    viable=int(n>=22 and (c if direction=='D' else b)>0)
    def matched(s,k):
        return int(viable and shape and k>0 and z>0 and s>0 and
                   s*n>=y*k and (s*n)**2<=x*y*k*k and s*z*n>=y*y*k)
    if direction=='D':
        hit=equal=int(viable and shape and (v-w)*n>=(y-z)*c)
    else:
        hit,equal=matched(u,b),matched(v,c)
    return dict(shape=shape,support=viable,passed=hit,common=equal)
