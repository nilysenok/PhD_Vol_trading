"""K813. Retrospective certificates for fixed log forecast directions only."""
from dataclasses import dataclass
import numpy as np


def weak(x, dates):
    """Minimum after downweighting at most one date; no renormalization."""
    _, k = np.unique(dates, return_inverse=True)
    k = k.ravel()
    sums = np.bincount(k, weights=x)
    worst = sums.argmax()
    result = x.sum() - max(0., sums[worst])
    keep = x[k != worst] if sums[worst] > 0 else x
    np.testing.assert_allclose(result, keep.sum(), atol=1e-12, rtol=1e-12)
    return result


@dataclass
class Ray:
    q: np.ndarray
    b: np.ndarray
    w: np.ndarray
    s: np.ndarray
    v: np.ndarray
    ident: np.ndarray

    def restrict(self, i):
        ix = self.ident == i
        return Ray(*(a[ix] for a in (self.q, self.b, self.w, self.s, self.v, self.ident)))

    def gain(self, t):
        x = self.b*t
        return self.w*(-self.q*np.expm1(-x)-x)

    def slope(self, t):
        return self.w*self.b*(self.q*np.exp(-self.b*t)-1)

    def personal(self):
        z = self.slope(0.)
        cap = (self.w*self.q*self.b**2*np.maximum(1., np.exp(-self.b))).sum()
        return dict(d0=z.sum(), dv=weak(z, self.v), c=cap)

    def measure(self):
        out = self.personal()
        d0 = out['d0']
        d1 = self.slope(1.).sum()
        gain = self.gain(1.).sum()
        if d0 <= 0.:
            best = 0.
        elif d1 >= 0.:
            best = gain
        else:
            lo, hi = 0., 1.
            for _ in range(64):
                t = (lo+hi)/2
                if self.slope(t).sum() > 0:
                    lo = t
                else:
                    hi = t
            best = self.gain((lo+hi)/2).sum()
        assert max(0., gain)-1e-12 <= best <= max(0., d0)+1e-12
        assert d0 >= d1-1.e-12
        return dict(**out, d1=d1, gain=gain, best=best, ds=weak(self.slope(0.), self.s))


def data(y, f, g, s, v):
    mask = y > 0
    n = mask.sum(0)
    assert n.min() > 0 and np.all(f > 0) and np.all(g > 0)
    ii, jj = np.nonzero(mask)
    assert (v[mask] > s[ii]).all()
    return Ray(y[mask]/f[mask], np.log1p((g[mask]-f[mask])/f[mask]),
               1./(len(n)*n[jj]), s[ii], v[mask], jj)


def joint(rays, family):
    assert family in ('H', 'V', 'I')
    if family == 'I':
        rays = [a.restrict(i) for a in rays for i in np.unique(a.ident)]
    def total(a, x):
        return x.sum() if family == 'H' else weak(x, a.v)
    delta = min(total(a, a.slope(0.)) for a in rays)
    cmax = max(a.personal()['c'] for a in rays)
    sign = 1 if delta > 1e-12 else -1 if delta < -1e-12 else 0
    lower = actual = 0.
    if sign > 0:
        assert cmax > 0
        step = min(1., delta/cmax)
        lower = step*delta/2
        actual = min(total(a, a.gain(step)) for a in rays)
        assert actual >= lower-1e-12
    return dict(family=family, delta=delta, cmax=cmax, sign=sign, lower=lower, actual=actual)
