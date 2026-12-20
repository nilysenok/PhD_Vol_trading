"""Independent label exclusions and implicit derivatives. CLI uses only generated arrays."""
from dataclasses import dataclass
import re
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from ..fundamental_2133 import verify_extend, verify_fit


@dataclass(frozen=True)
class _Prepared:
    arm: int
    design: np.ndarray
    ratio: np.ndarray
    dates: np.ndarray
    mass: np.ndarray
    score: np.ndarray
    curvature: np.ndarray
    factor: np.ndarray


def prepare(train, arm, beta):
    """Factor the strictly positive Hessian once, at the signed optimum."""
    b, x, y, v = train
    y, v = np.asarray(y, float), np.asarray(v, dtype='datetime64[D]')
    beta = np.asarray(beta, float)
    if arm not in (0, 4) or beta.shape != (22, 47) or not np.isfinite(beta).all():
        raise ValueError('expected 2134 or 2142 with a finite 22 by 47 coefficient array')
    expanded = verify_extend.extend(b, x, 1, 0)
    if y.shape != (*expanded.shape[:2], 22) or not np.isfinite(expanded).all():
        raise ValueError('incompatible training inputs')
    design = expanded.reshape(-1, 47)
    ratio = (np.where(y > 0, y, 0.) / b[:, :, None]).reshape(-1, 22)
    mass = verify_fit.weights(y, v, arm)
    weights = mass.reshape(-1, 22)
    log_ratio = np.full_like(ratio, -np.inf)
    np.log(ratio, where=weights > 0, out=log_ratio)
    log_ratio -= np.dot(design, beta.T)
    curvature = weights * np.exp(log_ratio)
    score = -weights * np.expm1(log_ratio)
    band, penalty = verify_fit._penalty(47, arm)
    error = np.linalg.norm(np.dot(score.T, design) + penalty(beta))
    if not np.isfinite(error) or error >= 1e-7:
        raise ArithmeticError(f'not stationary for these labels and arm: {error:g}')
    r, c = np.tril_indices(47)
    for h in range(22):
        effective = design * np.sqrt(curvature[:, h, None])
        block = np.dot(effective.T, effective)
        band[r-c, 47*h+c] += block[r, c]
    factor = cholesky_banded(band, lower=True)
    return _Prepared(arm, design, ratio, v, mass, score, curvature, factor)


def _exclude(obj, label):
    dates = obj.dates
    if re.fullmatch(r'[0-9]{4}Q[1-4]', label):
        first = np.datetime64(label[:4]+'-01') + 3*(int(label[-1])-1)
        subset = (dates >= first) & (dates < first+3)
    elif re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', label):
        subset = dates == np.datetime64(label)
    else:
        raise ValueError('expected a quarter or an ISO date')
    # Whole facts are removed at once across origins, names and lags.
    taken = subset & (obj.mass > 0)
    fixed = np.where(taken, 0., obj.mass)
    kept = fixed > 0
    count, target = kept.sum(axis=0), obj.mass.sum(axis=0)
    if np.any((count == 0) & (target > 0)):
        raise ValueError('M cannot restore mass on an empty name-horizon group')
    restored = kept * (target / np.maximum(count, 1))
    recounted = verify_fit.weights(kept, dates, obj.arm)
    np.testing.assert_allclose(restored.sum(axis=0), target, rtol=2e-13, atol=1e-13)
    return taken.reshape(-1, 22), (fixed, restored, recounted)


def solve(obj, label):
    """Return exact F/M/N fits and d beta/d epsilon for W(1-epsilon*group)."""
    taken, masses = _exclude(obj, label)
    # g(beta,epsilon) = g(beta,0) - epsilon*g_group(beta).
    # At zero the implicit equation is H beta' = +g_group.
    rhs = np.dot((obj.score*taken).T, obj.design)
    derivative = cho_solve_banded((obj.factor, True), rhs.ravel()).reshape(22, 47)
    _, penalty = verify_fit._penalty(47, obj.arm)
    change = np.dot(obj.design, derivative.T)
    lhs = penalty(derivative) + np.dot((obj.curvature*change).T, obj.design)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-10)
    coefficients = np.stack([verify_fit.fit(obj.design, obj.ratio, w.reshape(-1, 22), obj.arm)
                             for w in masses])
    if not np.isfinite(coefficients).all() or not np.isfinite(derivative).all():
        raise ArithmeticError('nonfinite result')
    return coefficients, derivative


def _synthetic():
    rng = np.random.default_rng(2142)
    b = rng.lognormal(-8., .4, (24, 17))
    x = rng.normal(0., .3, (*b.shape, 47))
    x[:, :, 0] = 1.
    x[:, :, 11:28] = np.eye(17)
    x[:, :, 28:45] = x[:, :, 1, None] * np.eye(17)
    t, i, h = np.indices((*b.shape, 22))
    start = np.array(['2014-12-01', '2015-01-01', '2015-04-01'], dtype='datetime64[D]')
    k = (t % 8) + h + 1
    d = start[t//8] + k
    y = rng.lognormal(-8., .7, (3, 17, 30))[t//8, i, k]
    y[(i+k+t//8) % 17 == 0] = 0.
    d[(k>26) & (t<8)] = np.datetime64('NaT')
    y[np.isnat(d)] = 0.
    design = verify_extend.extend(b, x, 1, 0).reshape(-1, 47)
    ratio = (y/b[:, :, None]).reshape(-1, 22)
    def count(mask):
        return len({(idx[1], d[idx]) for idx in zip(*np.where(mask))})
    n = count(y > 0)
    peak = 0.
    for arm in (0, 4):
        old = verify_fit.weights(y, d, arm)
        def optimum(w):
            return verify_fit.fit(design, ratio, w.reshape(-1, 22), arm)
        obj = prepare((b, x, y, d), arm, optimum(old))
        for label, removing in [('2014Q4', t < 8), ('2015Q1', (t>=8) & (t<16)),
                                ('2014-12-16', (t<8) & (k==15))]:
            chosen, (f, m, new) = _exclude(obj, label)
            np.testing.assert_array_equal(chosen.reshape(y.shape), removing & (y > 0))
            keep = (y>0) & ~removing
            np.testing.assert_array_equal(f, old*keep)
            np.testing.assert_allclose(m.sum(0), n/374, atol=1e-13, rtol=0.)
            np.testing.assert_allclose(new, m*count(keep)/n, atol=1e-14, rtol=0.)
            results, slope = solve(obj, label)
            assert results.shape == (3, 22, 47) and slope.shape == (22, 47)
            assert np.linalg.norm(slope) > 1e-5
            assert np.linalg.norm(results[0]-results[1]) > 1e-6
            assert np.linalg.norm(results[1]-results[2]) > 1e-6
            eps = 2.e-5
            centered = (optimum(old*(1.-eps*removing))-optimum(old*(1.+eps*removing)))/(2*eps)
            peak = max(peak, abs(slope-centered).max())
        assert np.all(solve(obj, '2014-12-01')[1] == 0)
    assert peak < 1e-8
    print(f'PASS F/M/N, arms 0 and 4, missing labels, quarter and date, max centered error {peak:.3g}')


if __name__ == '__main__':
    assert __debug__
    _synthetic()
