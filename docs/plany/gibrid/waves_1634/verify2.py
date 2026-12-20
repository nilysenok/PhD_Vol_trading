"""Independent check for the second wave of three-state forecasts."""

import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
    from independent import solve


def _pos(x):
    return (x > 1e-10).astype(np.intp)


def design(x, h, j, f):
    """Return each anchor, log direction and the count of positive signals."""
    if h not in (1, 5, 22) or f not in range(5):
        raise ValueError("invalid horizon or specification")
    base = x["J2"] if h == 22 else x["K2"]
    v = np.log(x["V"][j] / base)
    if v.ndim != 2 or v.shape[1] != 17:
        raise ValueError("expected 17 names per date")
    mean = second._market(v)
    profile = v - mean
    p_lag, c_lag = x["F"][4], x["F"][0]
    if h == 1:
        d = np.log(x["V"][23] / base)
        level = second._market(d)
        z = (level + profile, level - profile, d + profile / 2,
             level + v / 2, d + mean / 2)[f]
        t = (v, d, p_lag, v - d, c_lag)[f]
    else:
        p = np.log(x["V"][24] / base)
        if h == 5:
            sign = _pos(v) - _pos(-v)
            z = (p + profile / 2, p + v / 2, p - v / 2,
                 p + mean / 2, p + profile * sign / 2)[f]
            t = (v, mean, v * p, c_lag, p_lag)[f]
        else:
            z = (p + profile, p + v / 2, p - v / 2, p + mean, p + profile / 2)[f]
            t = (p_lag, c_lag, mean, v * p, v)[f]
    return base, z, _pos(z) + _pos(t)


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
    """Replay known profiles through the first wave's unrestricted fitter."""
    rng = np.random.default_rng(1684)
    shape = 31, 17
    a, b = rng.integers(-4, 5, size=(2, 31, 1)) / 8
    profile = (np.array([rng.permutation(17) for _ in range(31)]) - 8) / 16
    d = b + np.roll(profile, 1, axis=1)
    p = rng.integers(-8, 9, size=shape) / 8
    k = rng.lognormal(size=shape)
    factors = rng.choice([np.nan, 0, -1e-10, 1e-10, -1, 1], size=(5, *shape))
    sources = rng.lognormal(size=(25, *shape))
    sources[2], sources[23], sources[24] = k * np.exp(a + profile), k * np.exp(d), k * np.exp(p)
    bank = dict(K2=k, J2=k * np.exp(0.125), V=sources, F=factors)
    target = k * rng.lognormal(size=shape)
    target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1

    def batch(rows):
        return {key: value[..., rows, :] for key, value in bank.items()}

    periods = (slice(9), slice(9, 24))
    hist = [(batch(s), target[s]) for s in periods]
    current = batch(slice(24, None))
    worst = 0
    for h in (1, 5, 22):
        shift = 0.125 if h == 22 else 0
        mean = a - shift
        v, j = mean + profile, p - shift
        expected = {
            1: [(b + profile, v), (b - profile, d), (d + profile / 2, factors[4]),
                (b + v / 2, v - d), (d + a / 2, factors[0])],
            5: [(p + profile / 2, v), (p + v / 2, a), (p - v / 2, v * p),
                (p + a / 2, factors[0]), (p + profile * np.sign(v) / 2, factors[4])],
            22: [(j + profile, factors[4]), (j + v / 2, factors[0]), (j - v / 2, mean),
                 (j + mean, j * v), (j + profile / 2, v)],
        }[h]
        for f, (direction, signal) in enumerate(expected):
            anchor, z, group = design(bank, h, 2, f)
            assert anchor is bank["J2" if h == 22 else "K2"]
            state = (direction > 0).astype(int) + (signal > 1e-10)
            np.testing.assert_array_equal(group, state)
            np.testing.assert_allclose(z, direction, atol=1e-14)
            cold, zero = combine(current, h, 2, f, [])
            np.testing.assert_array_equal(cold, anchor[24:])
            np.testing.assert_array_equal(zero, np.zeros(55))

            # h=5, f=3 in second uses a raw log ratio and the external F[4] state.
            replay = []
            encoded = np.choose(state, [-1., 1., 0.])
            for s in periods:
                ratio = anchor[s] * np.exp(direction[s])
                past = dict(K2=anchor[s], V={2: ratio}, F={4: encoded[s]})
                replay.append((past, target[s]))
            ref = second._fit(replay, 5, 2, 3)
            pred, coef = combine(current, h, 2, f, hist)
            worst = max(worst, np.max(np.abs(coef - ref)))
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            weights = ref[4:].reshape(3, 17)[state[24:], np.arange(17)]
            forecast = anchor[24:] * np.exp(direction[24:] * weights)
            np.testing.assert_allclose(pred, forecast, rtol=1e-12)
    print(f"15 designs, cold and fitted forecasts, max coefficient error {worst:.3g}")


if __name__ == "__main__":
    _check()
