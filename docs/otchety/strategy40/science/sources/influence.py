"""Training-label sensitivity of the five fixed forecasts. No outcomes or readers."""
from datetime import date
import numpy as np
if __package__:
    from . import reliable_observed as r
else:
    import reliable_observed as r

c=r.c


def _gram(a,penalty):
    return c._product(a.T,a)/len(a) + penalty*np.eye(a.shape[1])


def _slope(a,b,penalty):
    # b has one row per query. Intercept is handled outside this function.
    # Shape is (queries, train), with no full train-by-train projection.
    if not a.shape[1]:
        return np.zeros((len(b),len(a)))
    result=c._product(a,np.linalg.solve(_gram(a,penalty),b.T)).T/len(a)
    return result-result.mean(axis=1,keepdims=True)


def _residual(a,u,penalty):
    # Apply the transpose of the actual residual operator, including the mean.
    v=u-u.mean(axis=1,keepdims=True)
    if a.shape[1]:
        v-=_slope(a,c._product(u,a),penalty)
    return v


def _array(x,z,seen):
    x,z=np.asarray(x,float),np.asarray(z,float)
    m=np.asarray(seen)
    if (x.ndim!=2 or z.ndim!=2 or len(x)!=len(z) or not min(*x.shape,z.shape[1])
            or m.dtype!=np.dtype(bool) or m.shape!=(len(x),) or np.any(z[~m]!=0)):
        raise ValueError('incompatible features or unobserved values')
    return x,z,m


def weights(x,z,observed,x_now,z_now,available,penalty=1.,quadratic=True):
    """Return one vector per queried forecast, in the units of the training label."""
    if type(quadratic) is not bool or not c._number(penalty) or penalty<=0:
        raise ValueError('model')
    a,p,old=_array(x,z,observed)
    b,q,new=_array(x_now,z_now,available)
    if (a.shape[1]!=b.shape[1] or p.shape[1]!=q.shape[1] or
            not np.any((a==old[:,None]).all(0) & (b==new[:,None]).all(0))):
        raise ValueError('availability must enter both designs')
    result={}
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        a,b=r.standard(a,b)
        p,q=r.standard(p,q)
        def pair(base,extended,s,t):
            result[base]=_slope(s,t,penalty)+1./len(a)
            result[extended]=result[base].copy()
            if old.any() and new.any():
                v,w=r.innovation(s[old],t[new],p[old],q[new])
                if v.shape[1]:
                    u=np.zeros((new.sum(),len(a)))
                    u[:,old]=_slope(v,w,penalty)
                    result[extended][new]+=_residual(s,u,penalty)
        pair(c.BASE,c.DELTA,a,b)
        result[c.RAW]=result[c.BASE].copy()
        if old.any() and new.any() and p.shape[1]:
            result[c.RAW][new]=_slope(np.column_stack((a,p)),
                                      np.column_stack((b[new],q[new])),penalty)+1./len(a)
        if quadratic:
            pair(c.QUAD,c.QDELTA,*r.standard(c._quadratic(a),c._quadratic(b),polynomial=True))
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError('nonfinite sensitivities')
    return result


def summarize(v,dates):
    """Maximum effect of a unit label shift on a single date, common or arbitrary."""
    v=np.asarray(v,float)
    dates=list(dates)
    if (v.ndim!=1 or not v.size or len(dates)!=v.size or not np.isfinite(v).all()
            or not all(type(d) is date for d in dates)):
        raise ValueError('one date per training weight')
    d=np.array([k.toordinal() for k in dates])
    _,idx=np.unique(d,return_inverse=True)
    common=np.bincount(idx,weights=v)
    bound=np.bincount(idx,weights=np.abs(v))
    out=dict(independent=float(np.linalg.norm(v)),by_day=float(np.linalg.norm(common)),
             one_label=float(max(abs(v))),one_day=float(max(abs(common))),
             one_day_bound=float(max(bound)),all_labels=float(bound.sum()))
    if not all(np.isfinite(x) for x in out.values()):
        raise ArithmeticError('sensitivity overflow')
    return out


def example(days=400,names=1,epsilon=0.001):
    """Fully known artificial past. The query breaks a nearly deterministic relation."""
    if days%4 or days<4 or names<1 or not 1.e-5<=epsilon<=.1:
        raise ValueError('example size or discrepancy')
    first=date(2015,1,1).toordinal()
    dates=[date.fromordinal(first+i) for i in range(days) for j in range(names)]
    x,v=np.repeat(np.tile([[-1,-1],[-1,1],[1,-1],[1,1]],(days//4,1)),names,axis=0).T
    design=np.column_stack((x,np.ones(len(x))))
    z=(x+epsilon*v)[:,None]
    w=weights(design,z,np.ones(len(x),bool),[[1,1]],[[0]],[True])
    extra=w[c.QDELTA][0]-w[c.QUAD][0]
    return summarize(extra,dates)


if __name__=='__main__':
    for n in (1,17):
        print(n,example(names=n))
