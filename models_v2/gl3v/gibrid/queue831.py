"""K834: matched positive conditional means on full versus compressed RV paths."""
import sys
import numpy as np

RULES = ('C', 'F', 'S', 'M')


def project(a):
    out = np.array(a, dtype=float, copy=True)
    out[..., :17] = out[..., :17].mean(-1, keepdims=True)
    out[..., 17:21] = out[..., 17:21].mean(-1, keepdims=True)
    return out


def sorted_path(a):
    out = np.array(a, dtype=float, copy=True)
    out[..., :17] = np.sort(out[..., :17], axis=-1)
    out[..., 17:21] = np.sort(out[..., 17:21], axis=-1)
    return out


def shape(rv):
    rv = np.asarray(rv, float)
    if rv.shape[-1] != 22 or not (np.isfinite(rv).all() and (rv > 0).all()):
        raise ValueError('invalid 22-session path')
    return np.sqrt(22.) * rv / rv.sum(-1, keepdims=True)


def squared(q, a):
    return np.sum((q[:, None, :] - a[None, :, :]) ** 2, axis=-1)


def distances(train_a, query_a, train_z, query_z):
    base = squared(query_z, train_z) / 3.
    c = squared(project(query_a), project(train_a)) + base
    f = squared(query_a, train_a) + base
    s = squared(sorted_path(query_a), sorted_path(train_a)) + base
    if (f + 1.e-10 < c).any():
        raise ValueError('orthogonal distance contract')
    return c, f, s


def ess(w, dates=None):
    w = np.asarray(w, float)
    if dates is not None:
        _, inverse = np.unique(dates, return_inverse=True)
        w = np.bincount(inverse, weights=w)
    return float(w.sum() ** 2 / np.dot(w, w)) if np.dot(w, w) else 0.


def temperature(d, reference):
    """Match point/date ESS with positive weights, without reading any response."""
    target, mass = ess(reference), float(reference.sum())
    n = len(d)
    if n == 0:
        return None, 0.
    shifted = d - d.min()
    tied = int((shifted <= 1.e-12).sum())
    if target < tied - 1.e-8 or target > n + 1.e-8:
        return None, 0.
    if abs(target - n) <= 1.e-8:
        return np.full(n, mass / n), 0.

    def weight(t):
        return np.exp(-t * shifted)

    hi = 1.
    while ess(weight(hi)) > target and hi < 2. ** 40:
        hi *= 2.
    if ess(weight(hi)) > target + 1.e-8:
        return None, hi
    lo = 0.
    for _ in range(80):
        mid = (lo + hi) / 2.
        if ess(weight(mid)) > target:
            lo = mid
        else:
            hi = mid
    result = weight((lo + hi) / 2.)
    result *= mass / result.sum()
    if abs(ess(result) - target) > 1.e-8:
        return None, (lo + hi) / 2.
    return result, (lo + hi) / 2.


def issue(train_a, query_a, train_z, query_z, ratio, v, b, parent, valid):
    """One name/h. All donors have distinct origin and target dates."""
    if len(np.unique(v)) != len(v):
        raise ValueError('duplicate personal target date')
    if not np.isfinite(ratio).all() or not (ratio > 0).all():
        raise ValueError('invalid historical response')
    out = np.broadcast_to(parent, (4, len(parent))).copy()
    stats = np.zeros((len(parent), 9))
    if not len(v):
        return out, stats
    c, f, s = distances(train_a, query_a, train_z, query_z)
    for k in range(len(query_a)):
        weights = [np.exp(-d[k] / 2.) for d in (c, f, s)]
        matched, t = temperature(c[k], weights[1])
        scores = [ess(w, v) for w in weights]
        scores.append(ess(matched, v) if matched is not None else 0.)
        ready = bool(valid[k] and len(v) >= 22 and min(scores) >= 22 - 1.e-10
                     and matched is not None)
        stats[k] = [*scores, t, weights[1].sum(), len(v), int(ready), 0.]
        if not ready:
            continue
        weights.append(matched)
        for j, w in enumerate(weights):
            mu = (22. + np.dot(w, ratio)) / (22. + w.sum())
            logshift = np.log(b[k] * mu / parent[k])
            out[j, k] = parent[k] * np.exp(np.clip(logshift, -.5, .5))
            stats[k, 8] += abs(logshift) > .5
        np.testing.assert_allclose(weights[3].sum(), weights[1].sum(), rtol=1.e-12)
        np.testing.assert_allclose(ess(weights[3], v), ess(weights[1], v), atol=1.e-8)
    assert np.isfinite(out).all() and (out > 0).all()
    assert abs(np.log(out / parent)).max(initial=0.) <= .5 + 1.e-12
    return out, stats


def self_test():
    rng = np.random.default_rng(831)
    a = shape(rng.lognormal(size=(50, 22)))
    np.testing.assert_allclose(project(project(a)), project(a))
    q = a[:3].copy()
    c, f, _ = distances(a, q, np.zeros((50, 3)), np.zeros((3, 3)))
    residual = squared(q - project(q), a - project(a))
    np.testing.assert_allclose(f, c + residual, atol=1.e-12)
    changed = a.copy()
    changed[:, :17] = changed[:, :17][:, ::-1]
    np.testing.assert_allclose(project(changed), project(a))
    np.testing.assert_allclose(sorted_path(changed), sorted_path(a))
    reflected_q = q.copy()
    reflected_q[:, :17] = reflected_q[:, :17][:, ::-1]
    reflected_q[:, 17:21] = reflected_q[:, 17:21][:, ::-1]
    reflected_a = changed.copy()
    reflected_a[:, 17:21] = reflected_a[:, 17:21][:, ::-1]
    np.testing.assert_allclose(squared(reflected_q, reflected_a), squared(q, a))
    assert squared(q[:1], changed[:1])[0, 0] > 0
    d = np.linspace(0., 4., 50)
    ref = np.exp(-d)
    match, t = temperature(d, ref)
    np.testing.assert_allclose(ess(match), ess(ref), atol=1.e-8)
    np.testing.assert_allclose(match.sum(), ref.sum())
    np.testing.assert_allclose(t, 1., atol=1.e-8)
    assert temperature(np.zeros(50), ref)[0] is None
    assert ess(np.ones(4), np.array([1, 1, 2, 2])) == 2.
    v = np.arange(50)
    out, stats = issue(a, q, np.zeros((50, 3)), np.zeros((3, 3)),
                       np.ones(50), v, np.ones(3), np.ones(3), np.ones(3, bool))
    np.testing.assert_allclose(out, np.ones((4, 3)), rtol=0., atol=1.e-14)
    assert stats[:, 7].all()
    cold, _ = issue(a, q, np.zeros((50, 3)), np.zeros((3, 3)),
                    np.ones(50) * 100., v, np.ones(3), np.ones(3), np.zeros(3, bool))
    np.testing.assert_array_equal(cold, np.ones((4, 3)))
    np.testing.assert_allclose(shape(np.ones((2, 22)) * 100), shape(np.ones((2, 22))))
    print('PASS: projection, shape, time order, ESS, matched mass, positive bounded issues')


if __name__ == '__main__' and '--self-test' in sys.argv:
    self_test()
