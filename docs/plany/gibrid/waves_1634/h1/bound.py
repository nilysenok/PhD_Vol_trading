"""Necessary conditions for changing only the common scale of D. Never emit forecasts."""
import numpy as np


def q(r):
    return r - 1 - np.log(r)


def state(d):
    med = np.median(np.log(d), axis=1)
    result = np.zeros(len(d), dtype=int)
    if len(d) > 23:
        history = np.lib.stride_tricks.sliding_window_view(med[:-2], 22)
        result[23:] = 1 + (med[22:-1] > np.quantile(history, .9, axis=1)).astype(int)
    return result


def clock(d):
    result = state(d)
    check = []
    past = []
    for row in d:
        if len(past) < 23:
            check.append(0)
        else:
            window = sorted(past[-23:-1])
            check.append(2 if past[-1] > .1 * window[18] + .9 * window[19] else 1)
        past.append(np.log(sorted(row)[8]))
    np.testing.assert_array_equal(result, check)
    for stop in (22, 23, len(d) // 2, len(d) - 1):
        changed = d.copy()
        changed[stop:] *= 100
        np.testing.assert_array_equal(result[:stop + 1], state(changed)[:stop + 1])
        np.testing.assert_array_equal(result[:stop + 1], state(d[:stop + 1]))
    return result


def projections(means, mass, margin):
    """Project onto each common log multiplier, allowing all others personal optima."""
    # Round outwards. Include unresolved cases and boundary points as possible.
    allowed = margin >= -1e-10
    mean, p = means[:, allowed], mass[:, allowed]
    count = mean.shape[1]
    if count == 0:
        return 0
    size = np.divide(margin[allowed] + 1e-10, p, out=np.zeros_like(p), where=p > 0)

    def edge(sign):
        a = np.zeros_like(p)
        b = size + 2
        # q(exp(-u)) = exp(-u)-1+u, u the distance from the minimum with sign.
        if sign < 0:
            b = np.log(2 * size + 4)
        for _ in range(60):
            mid = (a + b) / 2
            f = np.expm1(-sign * mid) + sign * mid
            a, b = np.where(f < size, mid, a), np.where(f < size, b, mid)
        assert np.all(np.expm1(-sign * b) + sign * b >= size - 1e-12)
        return np.where(p > 0, np.log(mean) + sign * (b + 1e-10), sign * np.inf)

    left, right = edge(-1), edge(1)
    # Maximum coverage occurs at some left endpoint, including -infinity.
    x = left[:, :, None]
    depth = ((x >= left[:, None, :]) & (x <= right[:, None, :])).sum(axis=2)
    return int(depth.max(axis=1).min())


def partition(r, w, groups, limit):
    _, group = np.unique(groups, return_inverse=True)
    mass = np.zeros((group.max() + 1, r.shape[1]))
    sums = np.zeros_like(mass)
    np.add.at(mass, group, w)
    np.add.at(sums, group, w * r)
    p = mass.sum(axis=1)
    mean = np.divide(sums.sum(axis=1), p, where=p > 0, out=np.ones_like(p))
    saving = (p * q(mean)).sum()
    lower = (w * q(r)).sum() - saving
    # Second calculation on valid cells alone via within-group residual ratios.
    j, i = np.nonzero(w)
    k = group[j]
    weights = 1 / (r.shape[1] * np.bincount(i)[i])
    residual = r[j, i] * np.bincount(k, weights=weights)[k] / np.bincount(k, weights=weights*r[j, i])[k]
    check = (weights * (residual - 1 - np.log(residual))).sum()
    assert abs(lower - check) < 1e-11
    personal = np.divide(sums, mass, out=np.ones_like(mass), where=mass > 0)
    floor = r.shape[1] * ((w * q(r)).sum(axis=0) - (mass * q(personal)).sum(axis=0))
    np.testing.assert_allclose(floor, r.shape[1]*(w*q(r/personal[group])).sum(axis=0), atol=1e-12, rtol=0)
    individually = int((limit - floor >= -1e-10).sum())
    jointly = projections(personal, mass * r.shape[1], limit - floor)
    assert 0 <= jointly <= individually
    return dict(saving=saving, floor=lower, independent_upper=individually,
                joint_upper=jointly, error=abs(lower - check))


def synthetic():
    r = np.tile([1., 1., 4.], (24, 1))
    w = np.full_like(r, 1 / r.size)
    limit = np.full(3, .001)
    same = partition(r, w, np.zeros(24), limit)
    assert (same['independent_upper'], same['joint_upper']) == (3, 2)
    assert partition(r, w, np.arange(24), limit)['joint_upper'] == 2
    assert partition(r, w, np.arange(24), 20 * limit)['joint_upper'] == 3
    assert partition(r, w, np.zeros(24), -limit)['joint_upper'] == 0
    d = np.ones((30, 17))
    d[22, :] = 2
    assert clock(d)[22:25].tolist() == [0, 2, 1]
