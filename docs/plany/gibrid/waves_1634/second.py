"""Independent reconstruction of the first five specifications by horizon."""

import numpy as np

if __package__:
    from .independent import solve
else:
    from independent import solve


_NAMES = 17


def _market(a):
    return np.broadcast_to(a.sum(axis=1, keepdims=True) / _NAMES, a.shape)


def design(x, h, j, f):
    """Return anchor, log direction and state for every date and name."""
    if h not in (1, 5, 22) or f not in range(5):
        raise ValueError("invalid horizon or specification")
    base = x["J2"] if h == 22 else x["K2"]
    v = np.log(x["V"][j] / base)
    if v.ndim != 2 or v.shape[1] != _NAMES:
        raise ValueError("expected 17 names per date")
    mean_v = _market(v)
    if h == 1:
        d = np.log(x["V"][23] / base)
        mean_d = _market(d)
        profile = v - mean_v
        z = (mean_d + profile, mean_d - profile, mean_v + (d - mean_d), d, mean_d)[f]
        t = (mean_d, profile, mean_v, v, v)[f]
    elif h == 5:
        z = v - mean_v if f == 2 else v
        t = (v, mean_v, v, x["F"][4], v * mean_v)[f]
    else:
        z = v - mean_v if f == 3 else v
        t = (x["F"][4], mean_v, x["F"][0], mean_v, v * x["F"][4])[f]
    state = np.select((t < -1e-10, t > 1e-10), (0, 1), default=2)
    return base, z, state


def _labels(state):
    return _NAMES * state + np.arange(_NAMES)


def _fit(hist, h, j, f):
    coef = np.zeros(4 + 3 * _NAMES)
    training = []
    for past, y in hist:
        valid = y > 0
        if valid.any():
            base, z, state = design(past, h, j, f)
            training.append((_labels(state)[valid], y[valid] / base[valid], z[valid]))
    if not training:
        return coef
    labels, r, z = (np.concatenate(part) for part in zip(*training))
    weight = np.ones_like(r)

    def level(group, strength, prior):
        return solve(group, r, z, weight, -1, 1, np.full(prior.size, strength), prior)

    coef[:1] = level(np.zeros_like(labels), 17, np.zeros(1))
    coef[1:4] = level(labels // _NAMES, 17, np.full(3, coef[0]))
    inherited = np.repeat(coef[1:4], _NAMES)
    coef[4:] = inherited if h == 1 and f == 4 else level(labels, 1, inherited)
    return coef


def combine(x, h, j, f, hist):
    """Fit on available historical targets and issue the current forecast."""
    base, z, state = design(x, h, j, f)
    coef = _fit(hist, h, j, f)
    return base * np.exp(z * coef[4:][_labels(state)]), coef


def _check():
    """Exercise all 15 cases using known market means and centered profiles."""
    rng = np.random.default_rng(1634)
    shape = 36, 17
    a = rng.integers(-2, 3, size=(36, 1)) / 8
    b = rng.integers(-2, 3, size=(36, 1)) / 8
    p = np.array([rng.permutation(17) - 8 for _ in range(36)]) / 16
    q = np.flip(p, axis=1)
    k = rng.lognormal(size=shape)
    factors = rng.choice([np.nan, 0, -1e-10, 1e-10, -1, 1], size=(5, *shape))
    sources = rng.lognormal(size=(25, *shape))
    sources[2] = k * np.exp(a + p)
    sources[23] = k * np.exp(b + q)
    bank = dict(K2=k, J2=k * np.exp(0.125), V=sources, F=factors)
    y = k * rng.lognormal(size=shape)
    y[::3, 1::3], y[1::3, 1::3], y[2::3, 1::3] = 0, np.nan, -1

    def batch(rows):
        return {key: value[..., rows, :] for key, value in bank.items()}

    hist = [(batch(s), y[s]) for s in (slice(11), slice(11, 29))]
    current = batch(slice(29, None))
    valid = np.isfinite(y) & (y > 0) & (np.arange(36)[:, None] < 29)
    largest = 0
    for h in (1, 5, 22):
        mean = a - (0.125 if h == 22 else 0)
        v = mean + p
        test = {
            1: [(b + p, b), (b - p, p), (a + q, a), (b + q, v), (b, v)],
            5: [(v, v), (v, a), (p, v), (v, factors[4]), (v, v * a)],
            22: [(v, factors[4]), (v, mean), (v, factors[0]), (p, mean), (v, v * factors[4])],
        }[h]
        for f, (direction, signal) in enumerate(test):
            base, z, state = design(bank, h, 2, f)
            assert base is bank["J2" if h == 22 else "K2"]
            np.testing.assert_allclose(z, np.broadcast_to(direction, shape), atol=1e-14)
            signs = np.broadcast_to(signal, shape)
            expected = np.full(shape, 2)
            expected[signs > 1e-10] = 1
            expected[signs < -1e-10] = 0
            np.testing.assert_array_equal(state, expected)
            cold, zero = combine(current, h, 2, f, [])
            np.testing.assert_array_equal(cold, base[29:])
            np.testing.assert_array_equal(zero, np.zeros(55))
            pred, coef = combine(current, h, 2, f, hist)
            grid = coef[4:].reshape(3, 17)
            selected = grid[expected[29:], np.arange(17)]
            np.testing.assert_allclose(pred, base[29:] * np.exp(z[29:] * selected), rtol=1e-14)
            for idx, value in enumerate(coef):
                take = valid.copy()
                prior = 0
                if 1 <= idx < 4:
                    prior = coef[0]
                    take &= expected == idx - 1
                if idx >= 4:
                    group, name = divmod(idx - 4, 17)
                    prior = coef[1 + group]
                    if h == 1 and f == 4:
                        assert value == prior
                        continue
                    take &= (expected == group) & (np.arange(17) == name)
                forecast = base[take] * np.exp(z[take] * value)
                slope = (z[take] * (1 - y[take] / forecast)).sum()
                slope += (17 if idx < 4 else 1) * (value - prior)
                residual = abs(value - np.clip(value - slope, -1, 1))
                assert residual < 1e-10
                largest = max(largest, residual)
    print(f"15 designs, cold and fitted forecasts, max KKT residual {largest:.3g}")


if __name__ == "__main__":
    _check()
