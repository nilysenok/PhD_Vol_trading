"""Training design only, no target, weighting, screening result or order."""
from datetime import date
import numpy as np
from scipy.linalg import svd, lstsq
if __package__:
    from . import reliable_observed as r
else:
    import reliable_observed as r


def _design(a,z):
    # Estimate the size of the retained subspace independently from GELSS.
    d=np.column_stack((np.ones(len(a)),a))
    u,s,_=svd(d,full_matrices=False,lapack_driver='gesvd')
    rank=int((s>r.TOL*s[0]).sum())
    _,_,check,_=lstsq(d,np.ones(len(d)),cond=r.TOL,lapack_driver='gelss')
    if rank!=check:
        raise ArithmeticError('unstable rank')
    u=u[:,:rank]
    projected=r.c._product(u,u.sum(0))
    if np.linalg.norm(np.ones(len(a))-projected)>r.TOL*np.sqrt(len(a)):
        raise ArithmeticError('constant outside retained subspace')
    v,_=r.innovation(a,a[:1],z,z[:1])
    return u,v


def _levels(u,groups):
    # B_ij = I(i belongs to j) / sqrt(number of rows belonging to j).
    # All products with B use group sums. No m by m residual matrix.
    tags,index,sizes=np.unique(groups,return_inverse=True,return_counts=True)
    total=np.zeros((len(tags),u.shape[1]))
    np.add.at(total,index,u)
    trace=float(len(tags)-np.sum((total/np.sqrt(sizes[:,None]))**2))
    bound=min(len(tags)-1,len(u)-u.shape[1])
    if not -1.e-8 <= trace <= bound+1.e-8:
        raise ArithmeticError('trace bound')
    return dict(groups=len(tags),dimension_bound=bound,
                trace=max(0.,min(float(bound),trace)))


def _report(a,z,groups):
    u,v=_design(a,z)
    by_group=_levels(u,groups)
    centered=z-z.mean(0)
    residual=centered-r.c._product(u,r.c._product(u.T,centered))
    source=np.sum(centered**2,axis=0)
    left=np.sum(residual**2,axis=0)
    ratios=[float(b/t) if t else None for t,b in zip(source,left)]
    common=[all(np.ptp(col[groups==g])==0 for g in np.unique(groups)) for col in z.T]
    if not np.isfinite(left).all() or not np.isfinite(source).all():
        raise ArithmeticError('nonfinite energy')
    remaining=len(a)-u.shape[1]
    if not remaining and v.shape[1]:
        raise ArithmeticError('retained numerical noise')
    return dict(rows=len(a),columns=a.shape[1],rank=u.shape[1],
                remaining=remaining,constant_by_group=common,
                fraction_left=ratios,retained_columns=v.shape[1],**by_group)


def audit(x,z,observed,release):
    """Match the two fixed designs. Group labels refer to actual release dates."""
    x,z,m=np.asarray(x,float),np.asarray(z,float),np.asarray(observed)
    if (x.ndim!=2 or z.ndim!=2 or len(x)!=len(z) or not min(*x.shape,z.shape[1])
            or m.dtype!=np.dtype(bool) or m.shape!=(len(x),) or not m.any()
            or np.any(z[~m]!=0) or not np.any((x==m[:,None]).all(0))):
        raise ValueError('features and mask')
    dates=list(release)
    if len(dates)!=len(x) or any(type(d) is not date for i,d in enumerate(dates) if m[i]):
        raise ValueError('known dates')
    groups=np.array([d.toordinal() for i,d in enumerate(dates) if m[i]])
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        a=r.standard(x,x[:1])[0]
        p=r.standard(z,z[:1])[0]
        q=r.c._quadratic(a)
        q=r.standard(q,q[:1],polynomial=True)[0]
        return {name:_report(mat[m],p[m],groups) for name,mat in (('X',a),('Q',q))}


def examples():
    # Three experiments differing only in X. Identical counts and identical Z.
    gen=np.random.default_rng(430)
    days=158
    release=[date.fromordinal(date(2015,1,1).toordinal()+i) for i in range(days) for _ in range(2)]
    n=2*days
    all_present=np.ones(n,bool)
    z=np.repeat(gen.normal(size=(days,1)),2,axis=0)
    full=gen.normal(size=(n,27))
    shared=np.repeat(full[::2],2,axis=0)
    duplicate=np.tile(full[:,:3],(1,9))
    for label,a in [('general',full),('shared',shared),('duplicates',duplicate)]:
        yield label,audit(np.column_stack((a,all_present)),z,all_present,release)


if __name__=='__main__':
    for name,pair in examples():
        for key,row in pair.items():
            print(name,key,row)
