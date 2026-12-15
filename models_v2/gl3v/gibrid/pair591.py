"""К594. Relative allocation on a strictly historical 17-name panel."""
import numpy as np
from scipy.special import expit

N = 17
IDS = np.arange(N)
S = ('O','A','C','J')
METHODS = ('P','M','E')
RULES = ('B',)+tuple(m+s+t for m in METHODS for s in S for t in 'FV')


def score(w,u):
    f = np.broadcast_to(w[:N],u.shape)
    return f if len(w)==N else f+(w[N:2*N]+w[-1])*u


def unroll(g,l,u,extended):
    if not extended:
        return g.sum(axis=0),l.sum(axis=0)
    ga = g.sum(axis=0)
    gd = (g*u).sum(axis=0)
    a = l.sum(axis=0)
    cross = np.einsum('tij,tj->ij',l,u)
    d = np.einsum('tij,ti,tj->ij',l,u,u)
    ad = cross.sum(axis=1,keepdims=True)
    dd = d.sum(axis=1,keepdims=True)
    return np.r_[ga,gd,gd.sum()],np.block([[a,cross,ad],[cross.T,d,dd],
                                           [ad.T,dd.T,np.array([[dd.sum()]])]])


def objective(r,o,u,method,extended):
    if r.shape!=o.shape or r.shape!=u.shape or r.shape[1]!=N:
        raise ValueError('input')
    if not np.isfinite(u).all() or not (np.isfinite(r[o])&(r[o]>=0)).all():
        raise ValueError('nonfinite')
    r = np.where(o,r,0.)
    q = o.sum(axis=1,keepdims=True)
    mass = o*np.maximum(0,q-1)/(N*(N-1))
    if method=='M':
        mass = o*(mass.sum()/max(1,o.sum()))
    ridge = np.full(N if not extended else 2*N+1,22./N)
    if extended:
        ridge[-1] = 22.
    if method=='P':
        # Ordered terms in the objective, each unordered pair counted once.
        weight = (2./N**2)*r[:,:,None]*o[:,None,:]
        weight[:,IDS,IDS] = 0.
    elif method not in ('M','E'):
        raise ValueError('method')

    def fn(w):
        f = score(w,u)
        if method=='P':
            gap = f[:,:,None]-f[:,None,:]
            v = np.sum(weight*np.logaddexp(0.,-gap))
            neg = expit(-gap)
            flux = weight*neg
            g = (flux.swapaxes(1,2)-flux).sum(axis=2)
            l = -(weight+weight.swapaxes(1,2))*neg*neg.swapaxes(1,2)
            l[:,IDS,IDS] = -l.sum(axis=2)
        else:
            y = r*np.exp(-f)
            v = np.sum(mass*(y+f))
            g = mass*(1.-y)
            l = np.zeros((*f.shape,N))
            l[:,IDS,IDS] = mass*y
        grad,hess = unroll(g,l,u,extended)
        grad += ridge*w
        hess += np.diag(ridge)
        return v+np.sum(ridge*w*w)*.5,grad,hess

    return fn


def solve(r,o,u,method,extended):
    fn = objective(r,o,u,method,extended)
    x = np.zeros(2*N+1 if extended else N)
    old,g,h = fn(x)
    for it in range(80):
        norm = np.linalg.norm(g)
        if norm<2.e-12:
            break
        step = np.linalg.solve(h,g)
        descent = np.sum(step*g)
        for k in range(45):
            scale = .5**k
            candidate = x-scale*step
            if np.max(abs(score(candidate,u)),initial=0.)>500.:
                continue
            new,grad,hess = fn(candidate)
            if (new<old-1.e-4*scale*descent or
                (new<=old+1.e-13*max(1.,abs(old)) and np.linalg.norm(grad)<norm)):
                old,g,h,x = new,grad,hess,candidate
                break
        else:
            break
    norm = np.linalg.norm(g)
    if not np.isfinite(norm) or norm>1.e-9:
        raise ArithmeticError((method,norm))
    return x,norm


def allocate(b,active,f):
    good = active&(active.sum(axis=1,keepdims=True)>=2)
    raw = np.where(good,b*np.exp(f),b)
    scale = np.divide(np.where(good,raw,0.).sum(axis=1),np.where(good,b,0.).sum(axis=1),
                      out=np.ones(len(b)),where=good.any(axis=1))
    new = np.where(good,raw/scale[:,None],b)
    if not (np.isfinite(new)&(new>0)&np.isfinite(raw)&(raw>0)).all():
        raise ValueError('invalid forecast')
    np.testing.assert_allclose(new.sum(axis=1),b.sum(axis=1),atol=1.e-15,rtol=1.e-13)
    return raw,new


def query(frame,axis,names):
    """No row membership at s is needed. The supplied axis is exogenous."""
    if len(names)!=N or len(set(names))!=N:
        raise ValueError('universe')
    shape = (len(axis),N)
    panel = {s:np.zeros(shape) for s in ('B',*S)}
    panel['t'] = np.full(shape,-1,dtype=int)
    for i,name in enumerate(names):
        z = frame.loc[frame.ticker.eq(name)]
        days = z.date.to_numpy('datetime64[D]')
        if (days[1:]<=days[:-1]).any():
            raise ValueError('order')
        v = z.rv.to_numpy(float)
        j = z.jump.to_numpy(float)
        ok = (v>0)&np.isfinite(v)&~((name=='IRAO')&(days==np.datetime64('2015-01-20')))
        stop = days.searchsorted(axis)
        if (stop==0).any():
            raise ValueError('empty history')
        den = np.cumsum(ok)[stop-1]
        if (den==0).any():
            raise ValueError('empty positive')
        panel['B'][:,i] = np.cumsum(np.where(ok,v,0.))[stop-1]/den
        ix = stop[:,None]+np.arange(-22,0)
        use = (stop>=22)&ok[np.maximum(ix,0)].all(axis=1)
        w = v[ix[use]]
        m5 = w[:,17:].mean(axis=1)
        m17 = w[:,:17].mean(axis=1)
        panel['B'][use,i] = w.mean(axis=1)
        panel['A'][use,i] = (m5-m17)/(m5+m17)
        panel['C'][use,i] = w.max(axis=1)/w.sum(axis=1)
        panel['J'][use,i] = j[ix[use]].sum(axis=1)/w.sum(axis=1)
        units = np.rint(w*1.e12)
        panel['t'][use,i] = [int(17*sum(map(int,row[17:]))>5*sum(map(int,row[:17]))) for row in units]
    return panel


def labels(frame,axis,names,h):
    if h not in (1,5,22):
        raise ValueError('h')
    y = np.full((len(axis),N),np.nan)
    tp = np.full(y.shape,np.datetime64('NaT','D'))
    for i,name in enumerate(names):
        z = frame.loc[frame.ticker.eq(name)]
        d = z.date.to_numpy('datetime64[D]')
        ix = d.searchsorted(axis)
        known = (ix+h<len(d))&(axis==d[np.minimum(ix,len(d)-1)])
        pos = ix[known]+h
        y[known,i] = z.rv.to_numpy(float)[pos]
        tp[known,i] = d[pos]
    if (tp<=axis[:,None]).any():
        raise ValueError('target lag')
    return y,tp


def training(frame,axis,names,h,cut,p):
    y,tp = labels(frame,axis,names,h)
    broken = (np.array(names)=='IRAO')&(tp==np.datetime64('2015-01-20'))
    valid = (p['t']>=0)&(tp<cut)&(y>=0.)&np.isfinite(y)&~broken
    r = np.divide(y,p['B'],out=np.zeros_like(y),where=valid)
    return r,valid,tp
