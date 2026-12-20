"""Independent check for the seventeenth wave of nearest-name forecasts."""

import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
    from independent import solve


_OTHERS = np.nonzero(~np.eye(17, dtype=bool))[1].reshape(17, 16)


def _pos(a):
    return (a > 1e-10).astype(np.intp)


def _nearest(v, k):
    # Rows of _OTHERS are in ascending name order, the secondary sort key.
    distance = np.round(np.abs(v[:, _OTHERS] - v[:, :, None]), 8)
    order = np.argsort(distance, axis=-1, kind="stable")[:, :, :k]
    return np.take_along_axis(_OTHERS[None], order, axis=2)


def design(x, h, j, f):
    if h not in (1, 5, 22) or f not in range(5):
        raise ValueError("invalid horizon or specification")
    base = x["J2" if h == 22 else "K2"]
    v = np.log(x["V"][j] / base)
    if v.ndim != 2 or v.shape[1] != 17:
        raise ValueError("expected 17 names per date")
    peers = _nearest(v, (2, 4, 8, 12, 16)[f])
    rows = np.arange(len(v))[:, None, None]
    u = v - second._market(v)
    if h == 1:
        d = np.log(x["V"][23] / base)
        center = d[rows, peers].mean(axis=-1)
        z = center + u / 2
        state = _pos(d - center) + _pos(center)
    else:
        p = np.log(x["V"][24] / base)
        neighbors = p[rows, peers]
        center = neighbors.mean(axis=-1)
        if h == 5:
            gap = u - u[rows, peers].mean(axis=-1)
            z = p + gap
            state = _pos(p - center) + _pos(gap)
        else:
            width = np.abs(neighbors - p[:, :, None]).mean(axis=-1)
            z = p + v / 2 + (_pos(p) - _pos(-p)) * width
            state = _pos(p - center) + _pos(center)
    return base, z, state


def combine(x, h, j, f, hist):
    """Fit the same three levels as second._fit, including all 51 name weights."""
    base, z, state = design(x, h, j, f)
    coef = np.zeros(55)
    training = []
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = design(past, h, j, f)
            training.append((second._labels(group)[valid], target[valid] / anchor[valid],
                             direction[valid]))
    if training:
        labels, r, log_change = (np.concatenate(part) for part in zip(*training))
        weight = np.ones_like(r)

        def level(group, strength, prior):
            return solve(group, r, log_change, weight, -1, 1, np.full(prior.size, strength), prior)

        coef[:1] = level(np.zeros_like(labels), 17, np.zeros(1))
        coef[1:4] = level(labels // 17, 17, np.full(3, coef[0]))
        coef[4:] = level(labels, 1, np.repeat(coef[1:4], 17))
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(2584)
    shape = 24, 17

    def batch():
        k = rng.lognormal(size=shape)
        a = rng.integers(-2, 3, size=(25, *shape)) / 8
        a[2] += rng.uniform(-1e-9, 1e-9, size=shape)
        a[2, 0] = 0.
        a[24, :, :5] = [0., 5e-11, -5e-11, 2e-10, -2e-10]
        return dict(V=k*np.exp(a), K2=k, J2=k.copy())

    past, current = batch(), batch()
    target = rng.lognormal(size=shape)
    target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1
    worst = 0.
    for h in (1, 5, 22):
        base = past["J2" if h == 22 else "K2"]
        v, d, p = [np.log(past["V"][i]/base) for i in (2, 23, 24)]
        u = v - v.mean(axis=1, keepdims=True)
        order = np.empty((*shape, 16), dtype=int)
        for t, i in np.ndindex(shape):
            order[t, i] = sorted((j for j in range(17) if j != i),
                                  key=lambda j: (round(float(abs(v[t, i]-v[t, j])), 8), j))
        np.testing.assert_array_equal(_nearest(v, 16), order)
        for f, k in enumerate((2, 4, 8, 12, 16)):
            z = np.zeros(shape)
            state = np.zeros(shape, int)
            for t, i in np.ndindex(shape):
                ids = order[t, i, :k]
                D, P, U = [a[t, ids].mean() for a in (d, p, u)]
                B = np.mean(np.abs(p[t, ids] - p[t, i]))
                sign = np.sign(p[t, i]) if abs(p[t, i]) > 1e-10 else 0
                z[t, i] = {1: D + .5*u[t, i], 5: p[t, i]+u[t, i]-U,
                           22: p[t, i] + .5*v[t, i] + sign*B}[h]
                lhs, rhs = {1: (d[t, i]-D, D), 5: (p[t, i]-P, u[t, i]-U),
                            22: (p[t, i]-P, P)}[h]
                state[t, i] = int(lhs > 1e-10) + int(rhs > 1e-10)
            anchor, direction, group = design(past, h, 2, f)
            assert anchor is base
            np.testing.assert_array_equal(group, state)
            np.testing.assert_allclose(direction, z, atol=1e-14)
            replay = dict(K2=base, V={2: base*np.exp(z)},
                          F={4: np.choose(state, [-1., 1., 0.])})
            ref = second._fit([(replay, target)], 5, 2, 3)
            pred, coef = combine(current, h, 2, f, [(past, target)])
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            a, x, labels = design(current, h, 2, f)
            weights = ref[4:].reshape(3, 17)[labels, np.arange(17)]
            np.testing.assert_allclose(pred, a*np.exp(x*weights), rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    print(f"PASS 15 designs, peer order, ties and sign thresholds, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
