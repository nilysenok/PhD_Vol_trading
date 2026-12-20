"""Verification of later holding rules, separate from execution code."""
import numpy as np
from series03.verify import check
from .verify import reserve,weekly


def verify199(p,sig):
    z,s,u=next(weekly(p))
    e=reserve(p,u,5)
    y=p.close[:,:,45]
    a=e.copy()
    for i,j in zip(*np.where(e)):
        a[i,j]=not (p.open[i,j,1]<=.98*y[i-1,j] and y[i,j]>=p.open[i,j,1])
        due=278
        for h in range(1,6):
            v=p.close[i+h-1,j]
            last=v[np.isfinite(v)][-1]
            if p.open[i+h,j,1]<=last*.98:
                due=h*54+2
                break
        assert sig['Banchor'][i-p.first,j]==due
    for k in 'ABD':
        check(p,sig,k,z,s,e,a if k=='A' else e)
        if k!='B':
            assert np.all(sig[k+'anchor']==278)
    c=np.roll(e,1,axis=0)
    check(p,sig,'C',np.roll(z,1,0),np.roll(s,1,0),c,c&(y<np.roll(y,1,0)))
    assert np.all(sig['Canchor']==224)
    assert all(np.all(sig[k+'weight']==1) for k in 'ABCD')
    return {k:46 for k in 'ABCD'}


def verify200(p,sig):
    z,s,u=next(weekly(p))
    e=reserve(p,u,5)
    a,b=e.copy(),e.copy()
    for i,j in zip(*np.where(e)):
        obs=np.isfinite(p.close[i-5:i,j,1:53])
        a[i,j]=np.isfinite(p.close[i-5:i+1,j,45]).all()
        b[i,j]=obs.all() or (obs[-1].all() and np.isfinite(p.close[i,j,1:46]).all())
        h=next((t for t in range(1,5) if not np.isfinite(p.close[i+t,j,45])),5)
        assert sig['Canchor'][i-p.first,j]==54*h+(8 if h==5 else 46)
    for k,m in zip('ABCD',(a,b,e,e)):
        check(p,sig,k,z,s,e,m)
        assert np.all(sig[k+'weight']==1)
        if k!='C':
            assert np.all(sig[k+'anchor']==278)
    p.allow_next=True
    return {k:46 for k in 'ABCD'}


def verify201(p,sig):
    from .verify_path import extended
    from .verify_trim import replay
    extended(p,sig)
    for k in 'ABCD':
        assert np.all(sig[k+'anchor']==278)
    p.special_replay=replay
    return {k:46 for k in 'ABCD'}
