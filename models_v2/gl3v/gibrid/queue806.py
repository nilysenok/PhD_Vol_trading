"""K809. Donor distributions mapped to the recipient's shifted harmonic centre."""
import numpy as np
from .queue805 import old,support,generate

RULES='AUCILVWT'


def centre(z):
    if not np.all(np.isfinite(z)&(z>0)):
        raise ValueError('positive ratios required')
    return (z/(1.+z)).sum(-1)/(1./(1.+z)).sum(-1)


def align(z,h):
    centre(z)
    if not np.all(np.isfinite(h)&(h>0)):
        raise ValueError('centre outside the support')
    lower,upper=h/z.max(),h/z.min()
    target=1./(1.+h)
    for _ in range(64):
        mid=lower+.5*(upper-lower)
        under=(1./(1.+mid[:,None]*z)).mean(1)>target
        lower=np.where(under,mid,lower)
        upper=np.where(under,upper,mid)
    a=lower+.5*(upper-lower)
    scaled=a[:,None]*z
    np.testing.assert_allclose(centre(scaled),h,rtol=1.e-11,atol=1.e-12)
    return a


def premia(x,h):
    delta=x-h[:,None]
    q=abs(delta)*(abs(delta)/(1+x))
    high=np.where(delta>0,q,0.)
    low=np.where(delta<0,q,0.)
    total=high.sum(1,keepdims=True)
    P=np.divide(high,total,out=np.zeros_like(high),where=total>0)
    L,U=low.mean(1),high.mean(1)
    np.testing.assert_allclose(h+L+U,x.mean(1),rtol=1.e-11,atol=1.e-12)
    return L,U,P


def network(history,cut,names,active):
    old.support(history,cut)
    k=len(names)
    a,L,U,count,match,shift=np.zeros((6,k,k))
    n=np.zeros(k,int)
    H=np.zeros(k)
    if active:
        s,v,i,z=map(np.concatenate,zip(*history))
        dates,donors=[],[]
        for j in range(k):
            mask=i==j
            order=np.argsort(v[mask])
            days=v[mask][order]
            n[j]=len(days)
            if len(np.unique(days))!=n[j]:
                raise ValueError('duplicate label')
            dates.append(days)
            donors.append(z[mask][order])
            H[j]=centre(donors[-1])
        density=[]
        for j,x in enumerate(donors):
            a[:,j]=align(x,H)
            a[j,j]=1.
            L[:,j],U[:,j],P=premia(a[:,j,None]*x,H)
            density.append(P)
        for i in range(k):
            for j in range(k):
                if i==j:
                    continue
                days,u,t=np.intersect1d(dates[i],dates[j],assume_unique=True,return_indices=True)
                count[i,j]=len(days)
                w=density[i][i,u]
                match[i,j]=np.sqrt(w*density[j][i,t]).sum()
                shift[i,j]=np.sqrt(w*density[j][i,t-1]).sum()
        assert np.isfinite(a+L+U+match+shift).all()
        assert max(match.max(),shift.max())<=1.+1.e-12
        self_mean=np.array([x.mean() for x in donors])
        np.testing.assert_allclose(H+L.diagonal()+U.diagonal(),self_mean,rtol=1.e-11)
    rows=[dict(ticker=name,donor=other,common=int(count[i,j]),a=a[i,j],minus=L[i,j],
               plus=U[i,j],match=match[i,j],shift=shift[i,j])
          for i,name in enumerate(names) for j,other in enumerate(names) if i!=j]
    return (H,n,L,U,match,shift),rows


def ratios(H,n,L,U,match,shift):
    if not n.any():
        return np.ones((len(n),len(RULES)))
    mask=~np.eye(len(n),dtype=bool)
    def average(x,w=1.):
        weights=mask*w
        return (weights*x).sum(1)/weights.sum(1)
    lo,hi=L.diagonal(),U.diagonal()
    I=H+lo+hi
    A=H+average(L)+hi
    upper=H+lo+average(U)
    C=H+average(L+U,1+match)
    T=H+average(L+U,1+shift)
    W=H+average(L+U)
    left=H+average(lo)+hi
    V=H+lo+average(hi)
    r=np.column_stack([A,upper,C,I,left,V,W,T])
    m=(22+n[:,None]*r)/(22+n[:,None])
    assert np.isfinite(m).all() and (m>0).all()
    np.testing.assert_allclose(m[:,0]+m[:,1]-m[:,3],m[:,6],rtol=1.e-11,atol=1.e-12)
    return m
