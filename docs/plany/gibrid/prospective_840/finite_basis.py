"""Pure symbolic-family operators; invented fixtures only, no source or fit reader."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


def readonly(a):
    value = np.array(a, copy=True); value.flags.writeable = False
    return value


def natural(x, knots, derivative=0):
    x, k = np.atleast_1d(np.asarray(x, float)), np.asarray(knots, float)
    if len(k) < 2 or not np.isfinite(k).all() or not (np.diff(k) > 0).all():
        raise ValueError('distinct fixed knots required; no adaptive deletion')
    if derivative not in (0, 2):
        raise ValueError('only value/second derivative operators')
    span = k[-1] - k[0]
    def d(j):
        if derivative == 0:
            return (np.maximum(x-k[j], 0.)**3-np.maximum(x-k[-1], 0.)**3)/(k[-1]-k[j])
        return 6*(np.maximum(x-k[j], 0.)-np.maximum(x-k[-1], 0.))/(k[-1]-k[j])
    linear = x if derivative == 0 else np.zeros(len(x))
    return np.column_stack([linear] + [(d(j)-d(len(k)-2))/span**2 for j in range(len(k)-2)])


def roughness(knots):
    # Two-point Gauss is exact for each quadratic B'' product on a knot interval.
    nodes, weights = np.polynomial.legendre.leggauss(2)
    result = np.zeros((len(knots)-1, len(knots)-1))
    for a, b in zip(knots[:-1], knots[1:]):
        x = (a+b)/2 + (b-a)*nodes/2
        second = natural(x, knots, 2)
        result += second.T @ (second*(weights*(b-a)/2)[:, None])
    return (result+result.T)/2


@dataclass(frozen=True)
class Geometry:
    mean_ell: float
    mean_r: float
    mean_c: object
    knots: object
    mean_b: object
    c_gram: object
    roughness: object


def geometry(ell, r, c, origin_weights, interior_count):
    ell, r, c, w = map(lambda a: np.asarray(a, float), (ell, r, c, origin_weights))
    if ell.ndim != 1 or r.shape != ell.shape or c.ndim != 2 or len(c) != len(ell) or w.shape != ell.shape:
        raise ValueError('common origin geometry shape')
    if not all(np.isfinite(a).all() for a in (ell, r, c, w)) or not (w > 0).all():
        raise ValueError('finite positive-weight geometry required')
    if not isinstance(interior_count, int) or interior_count < 0:
        raise ValueError('symbolic K instantiated only by the caller')
    p = w/w.sum(); mean_ell, mean_r = float(p@ell), float(p@r)
    mean_c = p@c; x = ell-mean_ell
    order = np.argsort(x, kind='stable'); xx, ww = x[order], p[order]
    inner = [xx[np.searchsorted(np.cumsum(ww), j/(interior_count+1), side='left')]
             for j in range(1, interior_count+1)]
    knots = np.array([xx[0], *inner, xx[-1]])
    basis = natural(x, knots)
    cc = np.column_stack((np.ones(len(c)), c-mean_c))
    gram = cc.T @ (cc*p[:, None])
    return Geometry(mean_ell, mean_r, readonly(mean_c), readonly(knots), readonly(p@basis),
                    readonly(gram), readonly(roughness(knots)))


def design(g, ell, r, c):
    ell, r, c = np.asarray(ell), np.asarray(r), np.asarray(c)
    centered_c = c-g.mean_c
    p = natural(ell-g.mean_ell, g.knots)-g.mean_b
    interactions = (centered_c[:, :, None]*p[:, None, :]).reshape(len(ell), -1)
    lower = np.column_stack((np.ones(len(ell)), centered_c, p, interactions))
    return lower, np.column_stack((lower, r-g.mean_r))


def source_penalty(g, lambda_base, lambda_rough):
    if lambda_base <= 0 or lambda_rough <= 0:
        raise ValueError('symbolic positive penalty constants required')
    matrix = np.kron(g.c_gram, g.roughness)
    return lambda_base*np.eye(len(matrix))+lambda_rough*matrix


def innovation_rank(old, new, weights, relative_tolerance):
    if relative_tolerance <= 0:
        raise ValueError('preregistered positive tolerance required')
    a, b = np.asarray(old, float), np.asarray(new, float)
    if b.ndim == 1: b = b[:, None]
    w = np.asarray(weights, float)
    if a.ndim != 2 or b.ndim != 2 or len(a) != len(b) or w.shape != (len(a),) or not (w > 0).all():
        raise ValueError('weighted innovation geometry shape')
    a, b = a*np.sqrt(w)[:, None], b*np.sqrt(w)[:, None]
    scale = np.linalg.svd(np.column_stack((a, b)), compute_uv=False)[0]
    tolerance = relative_tolerance*scale
    u, singular, _ = np.linalg.svd(a, full_matrices=False)
    kept = u[:, singular > tolerance]
    residual = b-kept@(kept.T@b)
    return int(np.sum(np.linalg.svd(residual, compute_uv=False) > tolerance))


def check():
    # All constants below are manufactured fixtures, not a model/card HP choice.
    n = 41; ell = np.linspace(-1., 1., n); r = np.sin(np.arange(n))
    c = np.column_stack((np.arange(n)/n, np.cos(np.arange(n))))
    w = np.ones(n); g = geometry(ell, r, c, w, 2)
    shifted = geometry(ell+np.log(100.), r+np.log(3./100.), c, w, 2)
    l, s = design(g, ell, r, c)
    l2, s2 = design(shifted, ell+np.log(100.), r+np.log(3./100.), c)
    np.testing.assert_allclose(l, l2, atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(s, s2, atol=1.e-12, rtol=1.e-12)
    np.testing.assert_allclose(source_penalty(g, 1., 2.), source_penalty(shifted, 1., 2.), atol=1.e-12)
    assert np.linalg.eigvalsh(g.roughness).min() >= -1.e-12
    assert np.linalg.eigvalsh(source_penalty(g, 1., 2.)).min() > 0
    outside = np.array([g.knots[0]-2, g.knots[-1]+2])
    np.testing.assert_allclose(natural(outside, g.knots, 2), 0., atol=1.e-12)
    right = natural(g.knots[-1]+np.arange(1., 4.), g.knots)
    np.testing.assert_allclose(right[2]-2*right[1]+right[0], 0., atol=1.e-12)
    beta = np.arange(l.shape[1], dtype=float)/100
    np.testing.assert_allclose(l@beta, s@np.r_[beta, 0.], atol=1.e-12)
    # Exact nested objective identity at embedding, no optimizer or fitted outcome.
    rho = np.ones(n); b = l@beta
    penalty_l = np.eye(len(beta))
    source_width = (c.shape[1]+1)*(len(g.knots)-1)
    penalty_l[-source_width:, -source_width:] = source_penalty(g, 1., 2.)
    penalty_s = np.zeros((len(beta)+1, len(beta)+1))
    penalty_s[:-1, :-1] = penalty_l; penalty_s[-1, -1] = 1.
    objective_l = np.sum(w*(rho*np.exp(-b)+b))+beta@penalty_l@beta
    bs = s@np.r_[beta, 0.]
    objective_s = np.sum(w*(rho*np.exp(-bs)+bs))+np.r_[beta, 0.]@penalty_s@np.r_[beta, 0.]
    assert abs(objective_l-objective_s) < 1.e-12
    # Future quote rows are excluded by prefix selection, never query-centered.
    clock = np.arange(n+3); prefix = clock < n
    future_ell = np.r_[ell, 999., -999., 8.]
    future_r = np.r_[r, 1., 2., 3.]; future_c = np.vstack((c, np.ones((3, 2))))
    old = geometry(future_ell[prefix], future_r[prefix], future_c[prefix], np.ones(n), 2)
    np.testing.assert_array_equal(old.knots, g.knots)
    np.testing.assert_array_equal(old.mean_b, g.mean_b)
    try: geometry(np.zeros(n), r, c, w, 2)
    except ValueError: pass
    else: raise AssertionError('tied source support silently accepted')
    try: geometry(np.r_[np.zeros(n-1), 1.], r, c, w, 2)
    except ValueError: pass
    else: raise AssertionError('boundary quantile silently moved')
    # Roundoff duplicate must be scaled to the original augmented design.
    duplicate = 2*l[:, 3]+3*l[:, 1]
    residual = duplicate-l@np.linalg.lstsq(l, duplicate, rcond=None)[0]
    reference = np.linalg.norm(np.column_stack((l, duplicate)), 2)
    assert np.linalg.norm(residual) < 100*np.finfo(float).eps*reference
    assert innovation_rank(l, duplicate, w, 1.e-12) == 0
    assert innovation_rank(l, r, w, 1.e-12) == 1
    return dict(passed=True, scope='MATH_ONLY_INVENTED_FIXTURES', unit_invariance=True,
        natural_linear_tails=True, roughness_psd=True, ridge_coercive=True,
        nested_zero_coefficient_identity=True, frozen_prefix_geometry=True,
        tied_knots_stop=True, duplicate_roundoff_source_scale=True,
        historical_source_values_read=0, model_fit_performed=False, numeric_hp_registered=False)


if __name__ == '__main__':
    result = check()
    target = Path(__file__).with_name('FINITE_PURE.json')
    assert result == json.loads(target.read_text())
    print('PASS finite spline/penalty/unit/prefix mathematics; invented fixtures only')
