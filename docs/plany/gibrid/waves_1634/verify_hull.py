"""Fenchel dual lower bound for absolute weighted QLIKE over a finite log hull."""

import numpy as np


def lower(Z, r, w, x):
    """Evaluate the dual even if x itself does not lie in the convex hull.

    For t = log(r) - u, f(t) = exp(t) - 1 - t has conjugate
    f*(s) = (1+s) log(1+s) - s for s >= -1. Thus f(t) >= s t - f*(s).
    The infimum over u subtracts the support function of the hull at w*s,
    whose value is the maximum over its vertices.
    """
    Z, r, w, x = (np.asarray(a, dtype=float) for a in (Z, r, w, x))
    if Z.ndim != 2 or not Z.shape[0] or r.shape != (Z.shape[1],) or w.shape != r.shape or x.shape != r.shape:
        raise ValueError("expected nonempty vertex matrix and three vectors matching its columns")
    if not all(np.isfinite(a).all() for a in (r, w, x)) or (r <= 0).any() or (w < 0).any():
        raise ValueError("need finite inputs, positive ratios and nonnegative masses")
    log_r = np.log(r)
    log_density = log_r - x
    s = np.expm1(log_density)
    # Keep log(1+s) as log_density even if s rounds to -1. Near zero, use
    # the series of exp(q) * q - expm1(q) to preserve its quadratic term.
    entropy = np.exp(log_density) * log_density - s
    small = np.abs(log_density) < 1e-3
    q = log_density[small]
    entropy[small] = q**2 * (.5 + q * (1/3 + q * (1/8 + q * (1/30 + q/144))))
    intercept = np.dot(w, s * log_r - entropy)
    support = np.einsum("ij,j->i", Z, w * s).max()
    value = intercept - support
    if not np.isfinite(value):
        raise ValueError("nonfinite dual objective")
    return float(value)


def _check():
    rng = np.random.default_rng(2084)
    worst = 0.
    for n in (1, 5, 23, 100):
        w = rng.uniform(.01, 2., n)
        r = rng.lognormal(size=n)
        log_r = np.log(r)
        zeros = np.zeros(n)
        # A singleton, an exactly attainable target and a strictly interior
        # segment optimum all have known minima.
        original = np.dot(w, r - 1 - log_r)
        np.testing.assert_allclose(lower(zeros[None], r, w, zeros), original, atol=1e-12)
        segment = np.vstack((zeros, 2 * log_r))
        assert lower(segment, r, w, log_r) == 0.
        # Along the constant-shift ray the optimal shift is log(weighted mean r).
        optimum = np.log(np.average(r, weights=w))
        shift = np.full(n, optimum)
        segment = np.vstack((zeros, 2 * shift))
        ratio = r / np.exp(shift)
        expected = np.dot(w, ratio - 1 - np.log(ratio))
        actual = lower(segment, r, w, shift)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        worst = max(worst, abs(actual - expected))
        for _ in range(25):
            vertices = np.vstack((zeros, rng.normal(size=(8, n))))
            mixture = rng.dirichlet(np.ones(9))
            u = np.einsum("i,ij->j", mixture, vertices)
            ratio = r / np.exp(u)
            feasible = np.dot(w, ratio - 1 - np.log(ratio))
            x = rng.normal(size=n)
            value = lower(vertices, r, w, x)
            assert value <= feasible + 1e-12
            np.testing.assert_allclose(lower(vertices[::-1], r, w * 3, x), 3 * value, rtol=1e-12)
    print(f"PASS 12 known minima, 100 mixtures and weight rescalings, max segment error {worst:.3g}")


if __name__ == "__main__":
    _check()
