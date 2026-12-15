"""К593. Unlabelled projections, then delayed univariate QLIKE scores."""
from math import fsum
import numpy as np

L = np.log(2.)


def checked(a,b):
    # NUM590. Compare every output to a separately accumulated dot product.
    expr = 'ij,j->i' if b.ndim==1 else 'ij,jk->ik'
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        v = a@b
    u = np.einsum(expr,a,b,optimize=False)
    m = np.einsum(expr,abs(a),abs(b),optimize=False)
    if (not (np.isfinite(v)&np.isfinite(u)&np.isfinite(m)).all() or
            (abs(v-u)>8*a.shape[1]*np.finfo(float).eps*m).any()):
        raise ArithmeticError('matrix product')
    return v


def rank_ok(a):
    if len(a)<a.shape[1]:
        return False
    s = np.linalg.svd(a,compute_uv=False)
    return bool(s[-1]>s[0]*1.e-7)


def select(w):
    take = []
    for j in range(4):
        if rank_ok(w[:,take+[j]]):
            take.append(j)
    return take


def projection(w,x):
    if w.shape!=(len(x),4) or not np.isfinite(w).all() or not np.isfinite(x).all():
        raise ValueError('invalid requests')
    take = select(w)
    mask = sum(1<<j for j in take)
    gamma = np.zeros(4)
    if not take:
        return mask,False,gamma
    a = w[:,take]
    gamma[take] = np.linalg.lstsq(a,x,rcond=None)[0]
    if np.max(abs(checked(a.T,x-checked(a,gamma[take]))))>1.e-10*max(1.,np.linalg.norm(a)*np.linalg.norm(x)):
        raise ArithmeticError('projection')
    return mask,rank_ok(np.column_stack((a,x))),gamma


def surprise(dates,w,x):
    """For each query use the projection frozen before its own month."""
    if np.any(dates[1:]<=dates[:-1]):
        raise ValueError('unsorted')
    months = dates.astype('datetime64[M]')
    cuts = np.r_[0,np.flatnonzero(months[1:]!=months[:-1])+1,len(x)]
    ready = np.zeros(len(x),bool)
    fitted = np.zeros(len(x))
    for j,r in zip(cuts[:-1],cuts[1:]):
        _,usable,g = projection(w[:j],x[:j])
        if usable:
            fitted[j:r] = np.einsum('ij,j->i',w[j:r],g)
            ready[j:r] = True
    return ready,fitted


def solve(u,z,weights=1.,prior=0.):
    if not len(u):
        return 0.
    if not (np.isfinite(u)&np.isfinite(z)&(z>=0.)).all():
        raise ValueError('response')
    v = weights*u
    c = fsum(v)-22*prior
    mass = v*z
    def deriv(t):
        with np.errstate(over='raise',invalid='raise'):
            return c+22*t-np.sum(mass*np.exp(-t*u))
    if deriv(0.)>=0.:
        return 0.
    if deriv(1.)<=0.:
        return 1.
    left,right = 0.,1.
    for _ in range(56):
        t = (left+right)*.5
        f = deriv(t)
        if f==0.:
            return t
        if f>0.:
            right = t
        else:
            left = t
    b = (left+right)*.5
    if abs(deriv(b))>1.e-11*max(1.,abs(c),fsum(abs(mass))):
        raise ArithmeticError('score')
    return b


def regress(w,e,z):
    if not len(z):
        return np.zeros(4),0.
    delta = np.linalg.solve(checked(w.T,w)+22*np.eye(4),checked(w.T,z-1.))
    if not rank_ok(np.column_stack((w[:,select(w)],e))):
        return delta,0.
    a = np.clip(checked(w,delta),-L,L)
    return delta,solve(e,z*np.exp(-a))


def pooled(u,z,individual,j):
    others = [b for i,b in individual.items() if i!=j]
    return solve(u,z,prior=fsum(others)/len(others) if others else 0.)


def common(dates,u,z):
    days,ids,n = np.unique(dates,return_inverse=True,return_counts=True)
    return len(days),solve(u,z,weights=1./n[ids.ravel()])


def archive(dates,w,x,tp,y,drop,a,b):
    # Excluded or unknown labels do not censor the request axis.
    ready,d = surprise(dates,w,x)
    ok = ready&~np.isnat(tp)&~drop
    if not (dates[ok]<tp[ok]).all() or not (y[ok]>=0).all():
        raise ValueError('labels')
    z = .5*(y[ok]/a[ok]+y[ok]/b[ok])
    return tp[ok],w[ok],np.column_stack((x[ok]-d[ok],x[ok],d[ok])),z


def present(hist,labels,cut):
    dates,w,x = hist
    ix = dates.searchsorted(cut)
    mask,ready,gamma = projection(w[:ix],x[:ix])
    tp,w1,u,z = labels
    j = tp.searchsorted(cut)
    if j and not tp[j-1]<cut:
        raise ValueError('immature')
    values = dict(nx=ix,last_s=str(dates[ix-1]) if ix else '',mask=mask,ready=int(ready),
                  n=j,last_tp=str(tp[j-1]) if j else '',**{f'g{i}':b for i,b in enumerate(gamma)})
    return values,(tp[:j],w1[:j],u[:j],z[:j])


def panel(history,cut,method,extras):
    names = sorted(history)
    info,parts = {},{}
    for t in names:
        info[t],parts[t] = present(*history[t],cut)
    book = {t:{} for t in names}
    for j in range(3 if extras else 1):
        ind = {t:solve(u[:,j],z) for t,(_,_,u,z) in parts.items() if len(z)}
        days,u0,z0 = [np.concatenate([p[l] for p in parts.values()]) for l in (0,2,3)]
        n,beta = common(days,u0[:,j],z0)
        for t,(tp,w,u,z) in parts.items():
            i = ind.get(t,0.)
            g = pooled(u[:,j],z,ind,t)
            if j==0:
                info[t].update(dates=n,I=i,G=g,D=beta)
                book[t].update(info[t])
                if extras:
                    book[t]['delta'],book[t]['eta'] = regress(w,u[:,0],z)
            else:
                book[t]['XR'[j-1]] = dict(I=i,G=g,D=beta)[method]
    return book


def actions(w,x,stats,method,extras):
    d = np.einsum('ij,j->i',w,np.array([stats[f'g{i}'] for i in range(4)]))
    ready = bool(stats['ready'])
    e = x-d
    raw = {name:e*stats[name] for name in 'IGD'}
    if extras:
        a = np.clip(checked(w,stats['delta']),-L,L)
        raw.update(X=x*stats['X'],R=d*stats['R'],W=a,WE=a+e*stats['eta'])
    out = {m:np.exp(np.clip(v,-L,L)) if ready else np.ones(len(x)) for m,v in raw.items()}
    flips = ready&(x*np.log(out[method])<0)
    clips = ready&(abs(raw[method])>L)
    return out,flips,clips
