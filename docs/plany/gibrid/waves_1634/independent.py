"""Independent grouped QLIKE check. Run this file to exercise synthetic cases."""

from typing import NamedTuple

import numpy as np


class _Rows(NamedTuple):
    ids: np.ndarray
    start: np.ndarray
    group: np.ndarray
    log_r: np.ndarray
    z: np.ndarray
    w: np.ndarray

    def total(self, a):
        return np.add.reduceat(a, self.start)


def _group(m, r, z, w, lo, hi, n):
    m = np.asarray(m)
    r, z, w = (np.asarray(a, float) for a in (r, z, w))
    if not -np.inf < lo < 0 < hi < np.inf:
        raise ValueError("invalid limits")
    if m.ndim != 1 or any(a.shape != m.shape for a in (r, z, w)):
        raise ValueError("expected equal length vectors")
    if m.size and (m.dtype.kind not in "iu" or m.min() < 0 or m.max() >= n):
        raise ValueError("invalid group index")
    if not all(np.isfinite(a).all() for a in (r, z, w)) or (r <= 0).any() or (w < 0).any():
        raise ValueError("need finite inputs, positive ratios and nonnegative weights")
    keep = np.flatnonzero(w > 0)
    order = keep[np.argsort(m[keep], kind="stable")]
    labels = m[order].astype(np.intp, copy=False)
    first = np.ones(labels.size, dtype=bool)
    first[1:] = labels[1:] != labels[:-1]
    return _Rows(labels[first], np.flatnonzero(first), np.cumsum(first) - 1,
                 np.log(r[order]), z[order], w[order])


def _search(rows, lo, hi, penalty, prior):
    """Find one minimizer per observed group using only the sign of the slope."""
    wz = rows.w * rows.z
    active = rows.total(np.abs(wz)) > 0

    def slope(x):
        residual = np.expm1(rows.log_r - rows.z * x[rows.group])
        return penalty * (x - prior) - rows.total(wz * residual)

    # f'' = penalty + sum(w * z**2 * exp(log_r - z*x)) >= 0.
    # When all wz vanish, the prior also resolves the unpenalized tie.
    left = np.full(prior.size, lo, float)
    right = np.full(prior.size, hi, float)
    at_left = slope(left) >= 0
    at_right = slope(right) <= 0
    interior = active & ~at_left & ~at_right
    if interior.any():
        for _ in range(54):
            point = (left + right) * 0.5
            sign = slope(point)
            left = np.where(sign <= 0, point, left)
            right = np.where(sign >= 0, point, right)
    optimum = np.where(at_left, lo, np.where(at_right, hi, (left + right) * 0.5))
    return np.where(active, optimum, prior)


def solve(m, r, z, w, lo, hi, penalty, prior):
    """Minimize each weighted loss plus penalty * (x - prior)**2 / 2."""
    penalty, prior = (np.asarray(a, float) for a in (penalty, prior))
    if prior.ndim != 1 or penalty.shape != prior.shape:
        raise ValueError("expected one penalty and prior per group")
    if not (np.isfinite(penalty) & (penalty >= 0) & (lo <= prior) & (prior <= hi)).all():
        raise ValueError("invalid penalty or prior")
    rows = _group(m, r, z, w, lo, hi, prior.size)
    out = prior.copy()
    out[rows.ids] = _search(rows, lo, hi, penalty[rows.ids], prior[rows.ids])
    return out


def bounds(m, r, z, w, lo, hi, n):
    """Lower and upper estimates of the absolute, unpenalized QLIKE minima."""
    rows = _group(m, r, z, w, lo, hi, n)
    zero = np.zeros(rows.ids.size)
    x = _search(rows, lo, hi, zero, zero)
    t = rows.log_r - rows.z * x[rows.group]
    delta = np.expm1(t)
    loss = rows.total(rows.w * (delta - t))
    slope = -rows.total(rows.w * rows.z * delta)
    # The tangent lies below the loss, with its minimum at one of the endpoints.
    tangent = loss + np.minimum((lo - x) * slope, (hi - x) * slope)
    # Outward allowance for floating-point evaluation, not interval arithmetic.
    pad = 8 * np.finfo(float).eps * (loss + rows.total(rows.w))
    lower, upper = np.zeros(n), np.zeros(n)
    lower[rows.ids] = np.maximum(0, tangent - pad)
    upper[rows.ids] = loss + pad
    return lower, upper


def _check():
    """Compare with scalar Brent roots and direct evaluation in ratio space."""
    from scipy.optimize import brentq

    def reference(r, z, w, limit, penalty, prior):
        def slope(x):
            return (w * z * (1 - r * np.exp(-z * x))).sum() + penalty * (x - prior)

        if not (w * z).any():
            return prior
        if slope(-limit) >= 0:
            return -limit
        if slope(limit) <= 0:
            return limit
        return brentq(slope, -limit, limit, xtol=1e-15)

    rng = np.random.default_rng(1634)
    n = 72
    max_dx = max_gap = 0.0
    for limit in (1, 2):
        for size in (0, 100, 1000, 10000):
            m = rng.integers(n - 1, size=size)
            r = rng.lognormal(size=size)
            z = rng.normal(size=size)
            w = rng.uniform(size=size)
            z[m == 0] = 0
            w[m == 1] = 0
            prior = rng.uniform(-limit, limit, n)
            penalty = rng.uniform(0.01, 1, n)
            x = solve(m, r, z, w, -limit, limit, penalty, prior)
            v = w * 0.01
            lower, upper = bounds(m, r, z, v, -limit, limit, n)
            for i in range(n):
                a, b, weight, mass = (u[m == i] for u in (r, z, w, v))
                expected = reference(a, b, weight, limit, penalty[i], prior[i])
                best = reference(a, b, mass, limit, 0, 0)
                ratio = a * np.exp(-b * best)
                q = (mass * (ratio - 1 - np.log(ratio))).sum()
                assert abs(x[i] - expected) < 1e-10
                assert 0 <= lower[i] <= q <= upper[i] and upper[i] - lower[i] < 1e-11
                max_dx = max(max_dx, abs(x[i] - expected))
                max_gap = max(max_gap, upper[i] - lower[i])
    print(f"max weight error {max_dx:.3g}, max QLIKE interval {max_gap:.3g}")


if __name__ == "__main__":
    _check()
