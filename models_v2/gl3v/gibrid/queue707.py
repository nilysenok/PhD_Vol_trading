"""K710. Intraday profile measurements and availability masks."""
import numpy as np
from .joint614 import BREAK


def profile(a):
    s=a.sum()
    return (.5/51+.5*a.sum(0)/s) if s else np.full(51,1./51)


def statistics(a):
    if a.shape!=(22,51) or not np.isfinite(a).all() or (a<0.).any():
        raise ValueError('grid')
    q=profile(a)
    h=max(.5*np.abs(q-profile(np.delete(a,i,axis=0))).sum() for i in range(22))
    if h>.5+1.e-12:
        raise ValueError('influence')
    return q,h,a.sum(1).max()/a.sum() if a.sum() else 0.


def address(energy,b,q):
    if not b>0. or (q<=0.).any() or abs(q.sum()-1.)>1.e-12:
        raise ValueError('scale')
    w=1./(51.*q)
    base=w.mean()*energy.sum()
    edge=w[0]*energy[0]+w[-1]*energy[-1]+w[1:-1].mean()*energy[1:-1].sum()
    u=w@energy
    m=np.roll(w,17)@energy
    x=w.copy()
    x[1:-1]=np.roll(w[1:-1],17)
    k=np.log((b+base)/(b+energy.sum()))
    s=np.log((b+u)/(b+base))
    if abs(s+k-np.log((b+u)/(b+energy.sum())))>1.e-12:
        raise ValueError('scale decomposition')
    return s,np.log((b+m)/(b+base)),k,np.log((b+u)/(b+edge)),np.log((b+x@energy)/(b+edge))


def measured(energy,b,history):
    q,h,w=statistics(history[22:])
    s,s17,k,v,v17=address(energy,b,q)
    so=address(energy,b,profile(history[:22]))[0]
    return np.array([s,s17,so,k,v,v17,h,w,h*s,w*s,h*s17])


def all_prior(valid,k,n):
    count=np.r_[0,np.cumsum(valid,dtype=int)]
    return (k>=n)&(count[k]-count[np.maximum(0,k-n)]==n)


def prior_b(dates,rv,name):
    if (dates[1:]<=dates[:-1]).any() or not (np.isfinite(rv)&(rv>=0.)).all():
        raise ValueError('S01')
    k=np.arange(len(dates))
    ok=all_prior((dates!=BREAK)|(name!='IRAO'),k,22)
    ok&=~all_prior(rv==0.,k,22)
    return ok


def masks(days,prices,rv,name,query):
    k=days.searchsorted(query)
    slots=np.isfinite(prices).all(1)
    scale=prior_b(days,rv,name)
    pieces=[]
    for n in (44,66):
        a,b,c=k>=n+22,all_prior(slots,k,n),all_prior(scale,k,n)
        pieces.extend([a,b,c,a&b&c])
    return np.column_stack(pieces).astype('u1')


def coverage(prices):
    ok=np.isfinite(prices)
    complete=ok.all(1)
    stops=np.r_[-1,np.flatnonzero(~complete),len(ok)]
    return dict(days=len(ok),complete=complete.sum(),run=int(np.diff(stops).max()-1),
                **{f'miss{i}':v for i,v in enumerate((~ok).sum(0))})
