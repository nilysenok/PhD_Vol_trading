"""Independent eighth wave with bounded directions and cross-name priors."""

import numpy as np

if __package__:
    from . import second, verify6
    from .independent import solve
else:
    import second
    import verify6
    from independent import solve


def _pos(a):
    return (a > 1e-10).astype(np.intp)


def design(x, h, j, f):
    if h not in (1, 5, 22) or f not in range(5):
        raise ValueError("invalid horizon or specification")
    base = x["J2" if h == 22 else "K2"]
    v = np.log(x["V"][j] / base)
    if v.ndim != 2 or v.shape[1] != 17:
        raise ValueError("expected 17 names per date")
    (trend, _, drawdown, _, total), (clock, _, common) = verify6._inputs(x)
    t = (drawdown - np.tanh(1.), trend, total, clock, common)[f]
    profile = v - second._market(v)
    if h == 1:
        d = np.log(x["V"][23] / base)
        z = second._market(d) + profile / 2
        group = np.where(t > 1e-10, 2, _pos(z))
    else:
        p = np.log(x["V"][24] / base)
        z = p + (profile if h == 5 else v) / 2
        group = _pos(t) + _pos(profile if h == 5 else z)
    return base, np.tanh(2 * z) / 2, group


def _fit(labels, r, z):
    g, curvature = np.zeros((2, 51))
    np.add.at(g, labels, z * (r - 1))
    np.add.at(curvature, labels, r * z**2)
    gradients = g.reshape(3, 17)
    hessians = curvature.reshape(3, 17)
    others = ~np.eye(17, dtype=bool)
    peer_g = np.einsum("si,ij->sj", gradients, others)
    peer_h = np.einsum("si,ij->sj", hessians, others)
    prior = np.clip(peer_g / (16 + peer_h), -1, 1)
    coef = np.zeros(55)
    coef[0] = np.clip(g.sum() / (17 + curvature.sum()), -1, 1)
    coef[1:4] = np.clip(gradients.sum(axis=1) / (17 + hessians.sum(axis=1)), -1, 1)
    coef[4:] = solve(labels, r, z, np.ones_like(r), -1, 1, 1 + curvature, prior.ravel())
    return coef


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    training = []
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = design(past, h, j, f)
            training.append((second._labels(group)[valid], target[valid] / anchor[valid],
                             direction[valid]))
    coef = _fit(*(np.concatenate(t) for t in zip(*training))) if training else np.zeros(55)
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(1984)
    shape = 24, 17
    k = rng.lognormal(size=shape)
    a, b = rng.integers(-4, 5, size=(2, 24, 1)) / 8
    u = np.array([rng.permutation(17) - 8 for _ in range(24)]) / 16
    p = rng.integers(-4, 5, size=shape) / 8
    sources = rng.lognormal(size=(25, *shape))
    sources[2] = k * np.exp(a + u)
    sources[23] = k * np.exp(b - u)
    sources[24] = k * np.exp(p)
    raw = rng.choice([np.nan, 0., -.5, .25, .95, 1e-10], size=(8, *shape))
    bank = dict(K2=k, J2=k * np.exp(.125), V=sources, R2=raw[:5], CL=raw[5:])
    target = k * rng.lognormal(size=shape)
    target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1

    def batch(rows):
        return {key: value[..., rows, :] for key, value in bank.items()}

    periods = (slice(7), slice(7, 16))
    hist = [(batch(s), target[s]) for s in periods]
    current = batch(slice(16, None))
    valid = (target > 0) & (np.arange(24)[:, None] < 16)
    names = np.arange(17)
    worst = 0.
    for h, direction in zip((1, 5, 22), (b + u/2, p + u/2, p + (a + u)/2 - .1875)):
        expected = .5 * np.tanh(2 * direction)
        for f, signal in enumerate((raw[2]-np.tanh(1.), raw[0], raw[4], raw[5], raw[7])):
            state = ((u if h == 5 else direction) > 1e-10).astype(int)
            if h == 1:
                state[signal > 1e-10] = 2
            else:
                state += signal > 1e-10
            anchor, z, group = design(bank, h, 2, f)
            assert anchor is bank["J2" if h == 22 else "K2"]
            np.testing.assert_array_equal(group, state)
            np.testing.assert_allclose(z, expected, atol=1e-14)
            cold, zero = combine(current, h, 2, f, [])
            np.testing.assert_array_equal(cold, anchor[16:])
            np.testing.assert_array_equal(zero, np.zeros(55))
            pred, coef = combine(current, h, 2, f, hist)
            weights = coef[4:].reshape(3, 17)[state[16:], names]
            np.testing.assert_allclose(pred, anchor[16:] * np.exp(expected[16:] * weights), rtol=1e-12)
            r = target / anchor
            g, curvature = expected * (r - 1), r * expected**2

            def estimate(mask, penalty):
                return np.clip(g[mask].sum() / (penalty + curvature[mask].sum()), -1, 1)

            for idx, value in enumerate(coef):
                if idx < 4:
                    check = estimate(valid if idx == 0 else valid & (state == idx - 1), 17)
                else:
                    regime, name = divmod(idx - 4, 17)
                    same = valid & (state == regime)
                    prior = estimate(same & (names != name), 16)
                    take = same & (names == name)
                    x = expected[take]
                    slope = (x * (1 - r[take] / np.exp(x * value))).sum()
                    slope += (1 + curvature[take].sum()) * (value - prior)
                    check = np.clip(value - slope, -1, 1)
                assert abs(value - check) < 1e-10
                worst = max(worst, abs(value - check))
    print(f"15 designs, cold and fitted forecasts, max diagnostic or KKT error {worst:.3g}")


if __name__ == "__main__":
    _check()
