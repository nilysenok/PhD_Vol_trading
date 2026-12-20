"""Affine lower bounds on equal-name RMSE and MAE of geometric forecast mixtures."""

import numpy as np


def cuts(Z, y, a, x, arithmetic):
    """Return scores of shape (2, M) in RMSE, MAE order.

    The residual is the signed distance from the outcome to the interval
    between current geometric and arithmetic predictions. Its two normalized
    dual vectors support the per-name norms. Positive components use the
    exponential tangent, negative components the arithmetic upper envelope.
    """
    Z, y, a, x, arithmetic = (np.asarray(v, dtype=float) for v in (Z, y, a, x, arithmetic))
    if y.ndim != 2 or y.shape[1] != 17 or any(v.shape != y.shape for v in (a, x, arithmetic)):
        raise ValueError("expected date-by-name arrays with 17 names")
    if Z.ndim != 3 or not len(Z) or Z.shape[1:] != y.shape:
        raise ValueError("expected vertices of shape (M,T,17)")
    use = (y > 0) & np.isfinite(y)
    if not all(np.isfinite(v[use]).all() for v in (a, x, arithmetic)) or (a[use] <= 0).any():
        raise ValueError("invalid input for an observed target")
    geometric = a[use] * np.exp(x[use])
    target = y[use]
    e = np.zeros_like(y)
    e[use] = np.maximum(geometric - target, 0.) - np.maximum(target - arithmetic[use], 0.)
    n = use.sum(axis=0)
    scale = 17 * np.sqrt(n) * np.hypot.reduce(e, axis=0)
    rmse = np.divide(e, scale, out=np.zeros_like(e), where=scale > 0)
    mae = np.divide(np.sign(e), 17 * n, out=np.zeros_like(e), where=n > 0)
    dual = np.stack((rmse[use], mae[use]))
    pos, neg = e[use] > 0, e[use] < 0
    # Split the common intercept from the terms varying across vertices.
    positive = dual[:, pos] * geometric[pos]
    negative = dual[:, neg] * a[use][neg]
    intercept = np.sum(positive * (1 - x[use][pos]), axis=1) - np.sum(dual * target, axis=1)
    scores = np.broadcast_to(intercept[:, None], (2, len(Z))).copy()
    if pos.any():
        scores += np.einsum("ki,mi->km", positive, Z[:, e > 0])
    if neg.any():
        scores += np.einsum("ki,mi->km", negative, np.exp(Z[:, e < 0]))
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite scale bound")
    return scores


def _check():
    rng = np.random.default_rng(2184)
    shape = 49, 17
    Z = rng.normal(0, .4, (13, *shape))
    a = rng.lognormal(size=shape)
    y = rng.lognormal(size=shape)
    y[::3, 5] = 0.
    y[::2, 4] = np.nan
    Z[:, :, 0] = 0.
    y[:, 0] = a[:, 0]
    valid = np.isfinite(y) & (y > 0)

    def metrics(errors):
        samples = [errors[:, i][valid[:, i]] for i in range(17)]
        return np.array([np.mean([np.sqrt(np.mean(v**2)) for v in samples]),
                         np.mean([np.mean(np.abs(v)) for v in samples])])

    def mix(weights, vertices):
        return np.einsum("m,mti->ti", weights, vertices)

    forecasts = a * np.exp(Z)
    worst = 0.
    for j in range(len(Z)):
        score = cuts(Z, y, a, Z[j], forecasts[j])
        assert score.shape == (2, len(Z))
        exact = metrics(forecasts[j] - y)
        worst = max(worst, np.max(np.abs(score[:, j] - exact)))
    for _ in range(60):
        current = rng.dirichlet(np.ones(len(Z)))
        x, upper = mix(current, Z), mix(current, forecasts)
        lower = a * np.exp(x)
        score = cuts(Z, y, a, x, upper)
        relaxed = metrics(np.clip(y, lower, upper) - y)
        at_current = np.einsum("km,m->k", score, current)
        worst = max(worst, np.max(np.abs(at_current - relaxed)))
        # A different geometric mixture must satisfy the same two inequalities.
        other = rng.dirichlet(np.ones(len(Z)))
        bound = np.einsum("km,m->k", score, other)
        true = metrics(a * np.exp(mix(other, Z)) - y)
        assert np.all(bound <= true + 1e-12)
    assert worst < 1e-12
    flat = cuts(Z, a, a, np.zeros(shape), a)
    np.testing.assert_array_equal(flat, np.zeros((2, len(Z))))
    print(f"PASS 13 vertices, 60 mixtures, zero residuals, max contact error {worst:.3g}")


if __name__ == "__main__":
    _check()
