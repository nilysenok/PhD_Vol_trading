"""К651. Apply a profile on a common donor support, with a matched placebo."""
import numpy as np

I,J = np.where(~np.eye(17,dtype=bool))
OTHER = np.stack([np.setdiff1d(np.arange(17),[i,j]) for i,j in zip(I,J)])
A,B = np.where(~np.eye(15,dtype=bool))
K,L = OTHER[:,A],OTHER[:,B]


def coefficients(c):
    # The first axis is the future recipient; diagonal entries are never used.
    v = c[I,J]
    level = (v*v).sum(axis=-1).mean()
    if c.shape[-1]==1:
        aux = c[K,L,0]
        minor = v*aux-c[I[:,None],L,0]*c[K,J[:,None],0]
        h = (aux*aux).mean(axis=-1)
        num = (aux*minor).mean(axis=-1,keepdims=True)
    else:
        normal = c[OTHER,J[:,None],::-1]*[1.,-1.]
        h = (normal*normal).sum(axis=-1).mean(axis=-1)
        minor = (normal*v[:,None,:]).sum(axis=-1)
        num = (minor[:,:,None]*normal).mean(axis=1)
    den = np.where(h+level>0,h+level,1.)[:,None]
    r,d = np.zeros_like(c),np.zeros_like(c)
    r[I,J],d[I,J] = num/den,h[:,None]*v/den
    return r,d,h


def project(c,d,r):
    n = c.shape[-1]
    def group(x,i):
        return x[i[:,None],OTHER].reshape(len(i),-1)
    const = np.broadcast_to(np.tile(np.eye(n),(15,1)),(len(I),15*n,n))
    personal = np.stack([group(x,i) for x in (c,d) for i in (I,J)],axis=-1)
    z = np.concatenate((const,personal),axis=-1)
    norm = np.sqrt((z*z).sum(axis=1,keepdims=True))
    u,s,_ = np.linalg.svd(z/np.where(norm>0.,norm,1.),full_matrices=False)
    u = u*(s>1.e-10*s[:,:1])[:,None,:]
    rows = np.stack([group(r,i) for i in (I,J)],axis=1)
    proj = np.einsum('tja,tba->tbj',u,np.einsum('tja,tbj->tba',u,rows))
    rest = rows-proj
    length = np.sqrt((rest*rest).sum(axis=2))
    active = (length>1.e-10*np.sqrt((rows*rows).sum(axis=2))).all(axis=1)
    a = np.where(active[:,None],rest[:,0],0.)
    ratio = length[:,0]/np.where(active,length[:,1],1.)
    b = np.where(active[:,None],rest[:,1]*ratio[:,None],0.)
    p = proj[:,0]
    return np.stack((p+a,p+b,p),axis=1),active,z


def profile(c):
    r,d,h = coefficients(c)
    parts,active,_ = project(c,d,r)
    weights = np.zeros((3,)+c.shape)
    for k,out in enumerate(weights):
        np.add.at(out,(I[:,None],OTHER),parts[:,k].reshape(len(I),15,-1)/240.)
    return weights,active.reshape(17,16).sum(axis=1),r,h


def act(c,x):
    w,n,r,h = profile(c)
    y = np.einsum('kijl,tjl->tik',w,x)
    raw = np.einsum('ijl,tjl->ti',c,x)/16.
    own = x[:,:,0] if x.shape[-1]==1 else x[:,:,0]-x[:,:,1]
    other = (own.sum(axis=1,keepdims=True)-own)/16.
    inputs = np.concatenate((y,raw[:,:,None],own[:,:,None],other[:,:,None]),axis=2)
    return inputs,(w,n,r,h)


def histories(days,rv,names):
    if np.isinf(rv).any() or np.any(rv<0.):
        raise ValueError('invalid RV')
    z = np.full_like(rv,np.nan,dtype=float)
    for i,name in enumerate(names):
        ok = np.isfinite(rv[:,i])
        if name=='IRAO':
            ok &= days!=np.datetime64('2015-01-20')
        idx = np.flatnonzero(ok)
        if len(idx)<=22:
            continue
        x = rv[idx,i]
        prev = np.lib.stride_tricks.sliding_window_view(x,22)[:-1].mean(axis=-1)
        use = prev>0.
        z[idx[22:][use],i] = (x[22:][use]-prev[use])/(x[22:][use]+prev[use])
    return z


def mature(rv,z,h):
    t = np.full(rv.shape,-1,int)
    for i in range(17):
        ix = np.flatnonzero(np.isfinite(rv[:,i]))
        t[ix[:-h],i] = ix[h:]
    good = np.isfinite(z).all(axis=1)
    s = np.flatnonzero((t>=0).all(axis=1))
    s = s[s>=2]
    s = s[good[s-1]&good[s-2]&np.isfinite(z[t[s],np.arange(17)]).all(axis=1)]
    same = (t[s]==t[s,:1]).all(axis=1)
    return s[same],t[s[same],0],int((~same).sum())


def inputs(z,t,kind):
    now = z[t]
    if kind=='V':
        now = np.maximum(0.,now)**2
    if kind=='A':
        return np.stack((now,z[t-1]),axis=2)
    return now[:,:,None]


def cov(y,x):
    n = len(y)
    if n==0:
        return np.zeros((17,17,x.shape[-1]))
    c = np.einsum('ti,tjl->ijl',y-y.mean(axis=0),x-x.mean(axis=0))/(n+22)
    c[np.arange(17),np.arange(17)] = 0.
    return c
