"""Invented finite-objective proof only: no source/native inputs or fitting."""
from datetime import date, timedelta
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import numpy as np
from docs.plany.gibrid.prospective_840.finite_basis import natural


def dot(x, y):
    return np.einsum('np,p->n', x, y, optimize=False)


def geometry(ell, ratio, c, w):
    p = w/math.fsum(w)
    center = lambda a: np.einsum('n,n...->...', p, a, optimize=False)
    x, u, cc = ell-center(ell), ratio-center(ratio), c-center(c)
    order = np.argsort(x, kind='stable'); xx, ww = x[order], p[order]
    knots = np.array([xx[0], *[xx[np.searchsorted(np.cumsum(ww), q, side='left')]
                              for q in (1/3, 2/3)], xx[-1]])
    if not (np.diff(knots) > 0).all():
        raise ValueError('TIED_PRIMARY_KNOTS')
    b = natural(x, knots); b -= center(b)
    q = np.column_stack((b, np.einsum('ni,nj->nij', cc, b, optimize=False).reshape(len(x), -1)))
    f = np.column_stack((np.ones(len(x)), cc))
    g = np.einsum('ni,n,nj->ij', f, p, f, optimize=False)
    jb = np.zeros((3, 3))
    nodes = np.array([-1/math.sqrt(3), 1/math.sqrt(3)])
    for a, end in zip(knots[:-1], knots[1:]):
        points = (a+end)/2+(end-a)*nodes/2
        dd = natural(points, knots, 2)
        jb += np.einsum('ni,nj->ij', dd, dd, optimize=False)*(end-a)/2
    return x, u, cc, knots, q, g, jb


def objective(x, r, w, penalty, beta):
    eta = dot(x, beta); predicted = r*np.exp(-eta)
    pb = dot(penalty, beta)
    value = math.fsum(w*(predicted+eta))+.5*math.fsum(beta*pb)
    grad = np.einsum('np,n->p', x, w*(1-predicted), optimize=False)+pb
    return value, grad


def check():
    n, m = 79, 9
    t = np.arange(n); origins = [date(2014, 1, 1)+timedelta(days=int(7*k)) for k in t]
    ages = t % 3
    elapsed = np.array([(s-date(2014, 1, 1)).days for s in origins], float)
    c = np.column_stack((ages/21, elapsed/(5*365.25),
                         np.sin(2*np.pi*elapsed/365.25), np.cos(2*np.pi*elapsed/365.25)))
    # Origin-age is not an extra nuisance: centered it duplicates cutoff-age.
    mean_age = Fraction(int(ages.sum()), len(ages))
    assert all(Fraction(int(a)+2)-(mean_age+2) == Fraction(int(a))-mean_age for a in ages)
    ell, ratio = 3+np.sin(t*.33)/3, .1*np.cos(t*.12)+.01*np.sin(t)
    out = geometry(ell, ratio, c, np.ones(n))
    x, u, cc, knots, q, g, jb = out
    shifted = geometry(ell+math.log(100), ratio+math.log(3/100), c, np.ones(n))
    for first, second in zip(out, shifted):
        np.testing.assert_allclose(first, second, atol=1e-10, rtol=1e-10)
    assert np.linalg.eigvalsh(jb).min() >= -1e-10
    idx = np.repeat(np.arange(m), n); tt = np.tile(t, m)
    z = np.column_stack((np.sin(idx+tt/5), np.cos(tt/10+idx), np.sin(tt/3-idx)))
    private = np.zeros((len(idx), 3*m))
    for row, i in enumerate(idx): private[row, 3*i:3*i+3] = z[row]
    xa = np.column_stack((private, np.ones(len(idx)), cc[tt]))
    xl = np.column_stack((xa, q[tt])); xs = np.column_stack((xl, u[tt]))
    assert [a.shape[1] for a in (xa, xl, xs)] == [3*m+5, 3*m+20, 3*m+21]
    pa = np.diag(np.r_[np.full(3*m, 22/17), np.full(5, 22.)])
    pl = np.zeros((len(pa)+15, len(pa)+15)); pl[:len(pa), :len(pa)] = pa
    pl[len(pa):, len(pa):] = 22*(np.eye(15)+np.kron(g, jb))
    ps = np.zeros((len(pl)+1, len(pl)+1)); ps[:-1, :-1] = pl; ps[-1, -1] = 22.
    assert np.linalg.eigvalsh(ps).min() >= 22/17-1e-9
    w = np.full(len(idx), 1/17); r = np.exp(np.sin(tt)/50+np.cos(idx)/100)
    ba = np.linspace(-.02, .02, xa.shape[1]); bl = np.r_[ba, np.zeros(15)]; bs = np.r_[bl, 0.]
    ja = objective(xa, r, w, pa, ba)[0]
    np.testing.assert_allclose([objective(xl, r, w, pl, bl)[0], objective(xs, r, w, ps, bs)[0]], ja, atol=1e-12, rtol=0.)
    beta = np.linspace(-.01, .01, xs.shape[1]); _, gradient = objective(xs, r, w, ps, beta)
    for coordinate in (0, 3*m, len(beta)-2, len(beta)-1):
        step = np.eye(len(beta))[coordinate]*1e-6
        fd = (objective(xs, r, w, ps, beta+step)[0]-objective(xs, r, w, ps, beta-step)[0])/2e-6
        np.testing.assert_allclose(fd, gradient[coordinate], atol=1e-6, rtol=1e-6)
    # A transformed certificate alone cannot certify original coordinates.
    gt = np.array([1e-12, 1e-12]); original = np.array([1000., .001])*gt
    assert abs(gt).max() < 1e-11 and abs(original).max() > 1e-11
    values = [('1.5', '1'), ('3', '2'), ('4.5', '3'), ('1.6', '1')]
    with localcontext() as ctx:
        ctx.prec = 7
        a = {Fraction(Decimal(v2))/Fraction(Decimal(v1)) for v2, v1 in values}
    with localcontext() as ctx:
        ctx.prec = 40
        b = {Fraction(Decimal(v2))/Fraction(Decimal(v1)) for v2, v1 in values}
    assert a == b and len(a) == 2
    # Future quote rows cannot alter a geometry explicitly restricted to prefix.
    future = geometry(np.r_[ell, 999.][:n], np.r_[ratio, -999.][:n], np.vstack((c, np.ones(4)))[:n], np.ones(n))
    for first, second in zip(out, future): np.testing.assert_array_equal(first, second)
    try: geometry(np.ones(n), ratio, c, np.ones(n))
    except ValueError: pass
    else: raise AssertionError('TIED_KNOTS_MUST_NOT_DROP_K')
    print('PASS:841 finite dims/nesting/densegradient/unit/calendar/Fraction/prefix/preconditioner; source/native/fit/quality0')


if __name__ == '__main__':
    check()
