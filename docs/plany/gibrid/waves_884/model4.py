"""Simultaneous issues. Only feature rows paired with resolved personal sessions enter G and B."""
import numpy as np


def mean(x):
    return x.mean(-1, keepdims=True)


def level(x):
    return -np.log(mean(np.exp(-x)))


def profile(x):
    return x-level(x)


def issue(x):
    f, xp, j, y = (x[t] for t in ('L_J','XP','origin','seen'))
    ok = j >= 0
    if (np.any(j >= np.arange(f.shape[1])[None,:,None]) or not np.array_equal(ok, y>0)
            or np.any(ok & (y!=y.max(axis=0)))):
        raise ValueError('Timing or cross-horizon target')
    a = np.log(xp/f)
    m = np.broadcast_to(mean(a), a.shape)
    b = a-m
    lag = (np.arange(3)[:,None,None], j.clip(min=0), np.arange(17))
    r = y/f[lag]
    e = np.where(ok, r-y/xp[lag]-a[lag], 0.)
    w = 1/(1+np.exp(-np.clip(mean(e).cumsum(1),-40,40)))
    p = np.where(ok.any(-1,keepdims=True).cumsum(1)>0, profile(w*a), 0.)
    k = ok.sum(0)
    full = k==3
    mass = ok / k.clip(min=1)
    size = np.log(np.array([2.,6.,23.]))
    distance = 1/(1+np.abs(size[:,None]-size[None,:]))
    eye = np.eye(3)[:,:,None,None]
    donors = ok*(1-eye)
    local = ok*distance[:,:,None,None]
    self_only = ok*eye
    # Matrices below use source x time x name. Only weights are indexed by recipient too.
    def estimate(weights, ratio=r, center=False):
        u, v = m[lag], b[lag]
        ma, mb = m, b
        if center:
            u, v = u-u.mean(0), v-v.mean(0)
            ma, mb = m-m.mean(0), b-b.mean(0)
        terms = np.stack((ratio*u*u, ratio*u*v, ratio*v*v, (ratio-1)*u, (ratio-1)*v))
        if weights.ndim==3:
            data = (terms*weights).sum((1,3))[:,None,:]
        else:
            data = np.einsum('estn,hstn->eht',terms,weights)
        for t in range(1, data.shape[-1]):
            data[:,:,t] += data[:,:,t-1]*(21/22)
        aa, ab, bb, l, q = data[...,None]
        det = (1+aa)*(1+bb)-ab*ab
        return np.clip(((l*(1+bb)-q*ab)*ma + (q*(1+aa)-l*ab)*mb)/det,-np.log(2),np.log(2))

    o = estimate(self_only)
    across = r.sum(0)
    names = r.sum(2, keepdims=True)
    s = np.stack([
        estimate(mass),
        estimate(donors/donors.sum(1,keepdims=True).clip(min=1)),
        estimate(full[None,:,:]*np.ones_like(r)/3),
        estimate(self_only*full),
        estimate(donors*full/2),
        estimate(local/np.where(k,local.sum(1,keepdims=True),1.)),
        estimate(mass,r*k/np.where(k,across,1.)),
        estimate(mass,r*ok.sum(2,keepdims=True)/np.where(names>0,names,1.)),
        estimate(ok*full/3,center=True),
        estimate(mass*(k>=2),(across-r)/(k-1).clip(min=1))
    ])
    scale, own = level(s), level(o)
    variance = (scale-own)**2
    discount = np.ones_like(variance)
    discount[:,:,1:] += variance[:,:,:-1].cumsum(axis=2)
    root = np.sqrt(discount)
    shift = np.concatenate([s, p+scale, profile(s)+own,
                            p+own+profile((s-o)/root), profile(s)+own+(scale-own)/root])
    return f*np.exp(shift)
