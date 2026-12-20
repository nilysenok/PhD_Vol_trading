"""Absolute QLIKE bounds on a two-dimensional box, using constrained Newton steps."""

import numpy as np


def _clip(t):
    return max(-1., min(1., t))


def _quadratic(a, b, g, h, aa, ab, bb):
    """Minimize the local quadratic on the interior or one of four edges."""
    det = aa * bb - ab * ab
    if det > 1e-13 * (aa * bb):
        x = a + (ab * h - bb * g) / det
        y = b + (ab * g - aa * h) / det
        if abs(x) <= 1 and abs(y) <= 1:
            return x, y
    # A singular quadratic also attains its minimum somewhere on the boundary.
    candidates = []
    for edge in (-1., 1.):
        x = _clip(a - (g + ab * (edge - b)) / aa) if aa else a
        y = _clip(b - (h + ab * (edge - a)) / bb) if bb else b
        candidates.extend(((x, edge), (edge, y)))

    def value(point):
        u, v = point[0] - a, point[1] - b
        return g * u + h * v + .5 * (aa * u*u + 2 * ab * u*v + bb * v*v)

    return min(candidates, key=value)


def _bisect(slope):
    if slope(-1.) >= 0:
        return -1.
    if slope(1.) <= 0:
        return 1.
    left, right = -1., 1.
    for _ in range(54):
        mid = (left + right) * .5
        if slope(mid) > 0:
            right = mid
        else:
            left = mid
    return (left + right) * .5


def _profile(x, y, log_r, w):
    """Fallback via bisection of the derivative after minimizing over b."""
    wx, wy = w * x, w * y

    def inner(a):
        t = log_r - x * a
        return _bisect(lambda b: -np.dot(wy, np.expm1(t - y * b)))

    def outer(a):
        return -np.dot(wx, np.expm1(log_r - x * a - y * inner(a)))

    a = _bisect(outer)
    return a, inner(a)


def bound(x, r, w):
    """Return lower and upper estimates of the minimum unnormalized weighted loss."""
    x, r, w = (np.asarray(u, dtype=float) for u in (x, r, w))
    if x.shape != (r.size, 2) or r.ndim != 1 or w.shape != r.shape:
        raise ValueError("expected an n by 2 matrix and two vectors of length n")
    if not all(np.isfinite(u).all() for u in (x, r, w)) or (r <= 0).any() or (w <= 0).any():
        raise ValueError("need finite regressors, positive ratios and positive weights")
    if not r.size:
        return 0., 0.
    u, v = x.T.copy()
    uu, uv, vv = u*u, u*v, v*v
    mass = w.sum()
    log_r = np.log(r)
    a = b = 0.
    for step in range(26):
        if step == 25:
            a, b = _profile(u, v, log_r, w)
        t = log_r - u * a - v * b
        delta = np.expm1(t)
        residual = w * delta
        g, h = -np.dot(residual, u), -np.dot(residual, v)
        # Minimum of the tangent on the box occurs at (-sign(g), -sign(h)).
        gap = abs(g) + a * g + (abs(h) + b * h)
        if gap <= 1e-11 * mass or step == 25:
            loss = np.dot(w, delta - t)
            pad = 32 * np.finfo(float).eps * (mass + loss)
            lower = max(0., loss - gap - pad)
            upper = loss + pad
            if not (0 <= lower <= upper and upper - lower < 2e-9 * mass):
                raise ArithmeticError("insufficient precision in QLIKE bounds")
            return float(lower), float(upper)
        curvature = w * np.exp(t)
        aa, ab, bb = (np.dot(curvature, column) for column in (uu, uv, vv))
        target_a, target_b = _quadratic(a, b, g, h, aa, ab, bb)
        da, db = target_a - a, target_b - b
        slope = g * da + h * db
        direction = u * da + v * db
        # Use the exact loss increment to avoid subtracting two nearly equal losses.
        scale = 1.
        for _ in range(30):
            change = scale * direction
            remainder = np.dot(curvature, np.expm1(-change) + change)
            if remainder <= -.9999 * scale * slope:
                break
            scale *= .5
        if scale == 1.:
            a, b = target_a, target_b
        else:
            a, b = _clip(a + scale * da), _clip(b + scale * db)


def _check():
    """Compare tangent intervals with separate scalar roots and direct ratio losses."""
    rng = np.random.default_rng(1934)
    widest = 0.
    for i in range(72):
        n = (50, 110, 150)[i // 24]
        x = rng.uniform(-1, 1, (n, 2)) * [1, 2]
        r = rng.lognormal(size=n)
        w = rng.uniform(.0001, .01, n)
        if i % 6 == 0:
            x[:] = 0.
        elif i % 6 == 1:
            x[:, 1] = x[:, 0]
        elif i % 6 == 2:
            x[:, 1] = x[:, 0] + rng.normal(size=n) * 1e-8
        elif i % 6 == 3:
            r = np.exp(x[:, 0] * .33 - x[:, 1] * .47)
        elif i % 6 == 4:
            r *= np.exp(2 * x[:, 0] - 2 * x[:, 1])
        a, b = _profile(x[:, 0], x[:, 1], np.log(r), w)
        ratio = r / np.exp(x[:, 0] * a + x[:, 1] * b)
        expected = np.sum(w * (ratio - 1 - np.log(ratio)))
        lo, hi = bound(x, r, w)
        assert 0 <= lo <= expected <= hi
        assert hi - lo < 2e-9 * w.sum()
        widest = max(widest, (hi - lo) / w.sum())
    # Identity regressors separate the coordinates. Exercise all nine faces
    # including the interior and verify that the input masses remain unscaled.
    for a in (-2., .2, 1.5):
        for b in (-1.5, -.2, 2.):
            w = np.array([3., 7.])
            log_r = np.array([a, b])
            t = log_r - np.clip(log_r, -1, 1)
            exact = np.dot(w, np.expm1(t) - t)
            lo, hi = bound(np.eye(2), np.exp(log_r), w)
            assert lo <= exact <= hi
    print(f"PASS 72 profile roots, 9 exact box cases, max relative interval {widest:.3g}")


if __name__ == "__main__":
    _check()
