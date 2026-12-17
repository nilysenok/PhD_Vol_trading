"""Independent literal 839 attribution. Pure arrays only; no source/report imports."""
import math
import numpy as np


def weights(y):
    y=np.asarray(y,float);valid=y>0
    assert y.ndim==2 and y.shape[1]==17 and np.isfinite(y[valid]).all()
    count=valid.sum(0);assert (count>0).all()
    return valid,np.broadcast_to(1./(17*count),y.shape)


def qlike(r):
    r=np.asarray(r,float);assert np.isfinite(r).all() and (r>0).all()
    return r-np.log(r)-1.


def contrast(y,F,G,w,valid):
    r=y[valid]/F[valid];q=y[valid]/G[valid];d=np.log(G[valid]/F[valid]);ww=w[valid]
    cells=np.zeros_like(y,float);cells[valid]=ww*(qlike(r)-qlike(q))
    linear=sum(float(a*(b-1)*c) for a,b,c in zip(ww,r,d))
    cost=sum(float(a*b*(math.expm1(-float(c))+c)) for a,b,c in zip(ww,r,d))
    ordinary=float(-cells.sum())
    np.testing.assert_allclose(ordinary,cost-linear,atol=2.e-12,rtol=0)
    assert cost>=-2.e-14
    return dict(linear_gain=linear,convex_cost=cost,ordinary_delta=ordinary),cells


def literal_parts(y,F,w,valid):
    yy=y[valid];ff=F[valid];ww=w[valid];W=float(ww.sum())
    if not W:return dict(W=0.,n=0,ordinary=0.,profile=0.,scale=0.)
    r=yy/ff;R=float(np.dot(ww,r)/W)
    ordinary=float(np.dot(ww,qlike(r)))
    profile=float(np.dot(ww,np.log(R/r)));scale=W*(R-math.log(R)-1.)
    np.testing.assert_allclose(ordinary,profile+scale,atol=2.e-12,rtol=0)
    return dict(W=W,n=int(valid.sum()),ordinary=ordinary,profile=profile,scale=scale)


def profile_contrast(y,F,G,w,valid):
    p=literal_parts(y,F,w,valid);q=literal_parts(y,G,w,valid)
    return dict(W=p['W'],n=p['n'],**{k:q[k]-p[k] for k in ('ordinary','profile','scale')})


def grouped_profile(y,F,G,w,valid,groups):
    groups=np.broadcast_to(groups,y.shape);out=dict(ordinary=0.,profile=0.,scale=0.)
    for key in np.unique(groups[valid]):
        take=valid&(groups==key);part=profile_contrast(y,F,G,w,take)
        for k in out:out[k]+=part[k]
    total,_=contrast(y,F,G,w,valid)
    np.testing.assert_allclose(out['ordinary'],total['ordinary_delta'],atol=2.e-12,rtol=0)
    return out


def concentration(cells):
    daily=cells.sum(1);top=np.sort(daily)[::-1];total=float(daily.sum())
    return dict(gain=total,positive_days=int((daily>0).sum()),days=len(daily),
        top_day_gain=float(top[0]),without_best_day=total-float(top[0]),
        without_best_five=total-float(top[:5].sum()))


def categories(active,eligible,common_only,fallback):
    private=eligible&active[None,:]
    assert np.array_equal(common_only,eligible&~active[None,:])
    assert np.array_equal(fallback,~eligible)
    result=dict(common_only=common_only,private=private,fallback=fallback)
    assert np.all(sum(x.astype(int) for x in result.values())==1)
    return result


def borrowed(cells,valid,masks):
    return {k:dict(assessed_rows=int((v&valid).sum()),issued_rows=int(v.sum()),
        gain=float(cells[v].sum())) for k,v in masks.items()}


def identity(q,q0,delta,eligible,active,rawS,rawK,bS,bK,parent,S,K):
    take=eligible&active[None,:];expected=np.zeros_like(parent)
    t,i=np.where(take)
    expected[t,i]=np.sum(delta[i]*(q[t]-q0),axis=1)/2.
    np.testing.assert_allclose((rawS-rawK)[eligible],expected[eligible],atol=2.e-12,rtol=0)
    np.testing.assert_allclose((bS-bK)[eligible],(np.clip(rawS,-.5,.5)-np.clip(rawK,-.5,.5))[eligible],atol=2.e-12,rtol=0)
    np.testing.assert_allclose(np.log(S[eligible]/K[eligible]),(bS-bK)[eligible],atol=2.e-12,rtol=0)
    np.testing.assert_array_equal(S[~eligible],parent[~eligible]);np.testing.assert_array_equal(K[~eligible],parent[~eligible])
    return float(np.max(abs((rawS-rawK)[eligible]-expected[eligible]),initial=0.))
