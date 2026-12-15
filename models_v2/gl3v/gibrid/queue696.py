"""K699. Frozen-anchor annual gradients and target-date influence."""
import numpy as np
from .queue687 import H

EPS=1.e-10


def sign(x):
    return np.where(x>EPS,1,np.where(x<-EPS,-1,0))


def cohort(r,z,c,v):
    """Arrays origin by ticker, destinations are ticker-specific."""
    if not (r.shape==z.shape==c.shape==v.shape and len(r)>1):
        raise ValueError('shape')
    if np.isnat(v).any() or (v[1:]<=v[:-1]).any() or (r<0).any() or not np.isfinite([r,z]).all():
        raise ValueError('cohort')
    n=len(r)
    dates=np.unique(v)
    m=r.mean(0)
    Z=z.mean(0)
    d=((r-1)*z).mean(0)
    l=np.divide((r*z).mean(0),m,out=np.full_like(m,np.nan),where=m>0)-Z
    ok=m>0
    np.testing.assert_allclose(d[ok],(m*l+(m-1)*Z)[ok],rtol=0.,atol=1.e-11)
    row=dict(m=m,Z=Z,d=d,l=l)
    for k in range(2):
        a=(c==k)
        count=a.sum(0)
        row['p'+str(k)]=count/n
        row['d'+str(k)]=np.divide((a*(r-1)*z).sum(0),count,out=np.full_like(m,np.nan),where=count>0)
    # Suffix/prefix sums avoid subtracting the only positive value.
    def drop(u):
        zero=np.zeros_like(u[:1])
        pre=np.concatenate([zero,u[:-1].cumsum(0)])
        post=np.concatenate([u[:0:-1].cumsum(0)[::-1],zero])
        return pre+post
    q=drop(r)
    alt=np.divide(drop(r*z),q,out=np.full_like(q,np.nan),where=q>0)-drop(z)/(n-1)
    entire=np.tile(l,(len(dates),1))
    entire[np.searchsorted(dates,v),np.arange(r.shape[1])]=alt
    good=np.isfinite(entire)
    lost=good & (sign(entire)!=sign(l)) & (sign(l)!=0)
    row.update(lo=np.where(good.any(0),np.where(good,entire,np.inf).min(0),np.nan),
               hi=np.where(good.any(0),np.where(good,entire,-np.inf).max(0),np.nan),
               undefined=(~good).sum(0),fragile=lost.sum(0))
    return row,dates,lost,good


def change(one,two):
    a,b=one[0],two[0]
    F,W,N=np.zeros((3,len(a['d'])))
    common=np.zeros(len(F),dtype=int)
    for state in ('0','1'):
        p,q=a['p'+state],b['p'+state]
        x,y=a['d'+state],b['d'+state]
        ok=(p*q)>0.
        common+=ok
        F[ok]+=((q-p)*(x+y))[ok]/2
        W[ok]+=((p+q)*(y-x))[ok]/2
        N+=np.where(ok,0.,np.nan_to_num(q*y)-np.nan_to_num(p*x))
    diff=b['d']-a['d']
    np.testing.assert_allclose(F+W+N,diff,rtol=0.,atol=1.e-11)
    reaction=(a['m']+b['m'])*(b['l']-a['l'])/2
    mass=(b['l']+a['l'])*(b['m']-a['m'])/2
    level=(b['m']-1)*b['Z']-(a['m']-1)*a['Z']
    avail=np.isfinite(reaction)
    np.testing.assert_allclose((reaction+mass+level)[avail],diff[avail],rtol=0.,atol=1.e-11)
    flip_d=sign(a['d'])*sign(b['d'])<0
    cross=sign(a['l'])*sign(b['l'])
    flip_l=cross<0
    stable=cross>0
    dates,lost,good=(np.concatenate((one[i],two[i])) for i in [1,2,3])
    if (dates[1:]<=dates[:-1]).any():
        raise ValueError('year overlap')
    valid=good[:,flip_l].all(1)
    freq=lost[:,flip_l].sum(1)
    peak=int(freq[valid].max()) if valid.any() else None
    date=str(dates[valid & (freq==peak)][0]) if peak else ''
    robust=flip_l & (good & ~lost).all(0)
    detail=dict(common=common,F=F,W=W,N=N,reaction=reaction,mass=mass,level=level,
        flip_d=flip_d.astype(int),flip_l=flip_l.astype(int),stable_l=stable.astype(int),robust=robust.astype(int))
    u=((common==2)&(abs(F)>abs(W)+abs(N)+EPS)).sum()
    w=(flip_d & stable).sum()
    totals=dict(F=abs(F).mean(),W=abs(W).mean(),N=abs(N).mean(),
        partial=(common!=2).sum(),missing=(~avail).sum(),flip_d=flip_d.sum(),flip_l=flip_l.sum(),
        S=u,V=w,A=peak,date=date,excluded=(~valid).sum(),robust=robust.sum(),
        passS=int(u>=9),passV=int(w>=9),passA=int(peak is not None and peak>=9))
    return detail,totals
