"""Independent seventh wave with horizon-specific projection signals."""

import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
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
    if "PRJ" in x:
        projections = x["PRJ"]
    else:
        if __package__:
            from .projection import lag
        else:
            from projection import lag
        projections = lag(x["s"], True)
    signals = projections[(1, 5, 22).index(h)]
    e, full = np.where(np.isnan(signals), 0., signals)
    t = (e, full, full - e, full - second._market(full), full * e)[f]
    profile = v - second._market(v)
    if h == 1:
        d = np.log(x["V"][23] / base)
        z = second._market(d) + profile / 2 + t
        group = np.where(t > 1e-10, 2, _pos(z))
    else:
        p = np.log(x["V"][24] / base)
        if h == 5:
            z = p + profile / 2 + t
            group = _pos(t) + _pos(profile)
        else:
            z = p + v / 2 + t
            group = _pos(z) + _pos(t)
    return base, z, group


def combine(x, h, j, f, hist):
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
        labels, ratio, log_change = (np.concatenate(part) for part in zip(*training))
        weights = np.ones_like(ratio)

        def level(group, strength, prior):
            return solve(group, ratio, log_change, weights, -1, 1, np.full(prior.size, strength), prior)

        coef[:1] = level(np.zeros_like(labels), 17, np.zeros(1))
        coef[1:4] = level(labels // 17, 17, np.full(3, coef[0]))
        coef[4:] = level(labels, 1, np.repeat(coef[1:4], 17))
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(1934)
    shape = 24, 17
    k = rng.lognormal(size=shape)
    a, b = rng.integers(-4, 5, size=(2, 24, 1)) / 8
    u = np.array([rng.permutation(17) - 8 for _ in range(24)]) / 16
    p = rng.integers(-4, 5, size=shape) / 8
    sources = rng.lognormal(size=(25, *shape))
    sources[2] = k * np.exp(a + u)
    sources[23] = k * np.exp(b - u)
    sources[24] = k * np.exp(p)
    raw = rng.choice([np.nan, 0., -.5, .25, .75], size=(3, 2, *shape))
    raw[:, 0, :, :2] = (1e-10, 2e-10)
    bank = dict(K2=k, J2=k * np.exp(.125), V=sources, PRJ=raw)
    target = k * rng.lognormal(size=shape)
    target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1

    def batch(rows):
        return {key: value[..., rows, :] for key, value in bank.items()}

    periods = (slice(7), slice(7, 16))
    hist = [(batch(s), target[s]) for s in periods]
    current = batch(slice(16, None))
    worst = 0.
    for idx, h in enumerate((1, 5, 22)):
        e, r = np.nan_to_num(raw[idx])
        initial = (b + u / 2, p + u / 2, p + (a + u) / 2 - .1875)[idx]
        for f, signal in enumerate((e, r, r-e, r-r.mean(axis=1, keepdims=True), e*r)):
            expected = initial + signal
            state = ((u if h == 5 else expected) > 1e-10).astype(int)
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
            replay = []
            encoded = np.choose(state, [-1., 1., 0.])
            for s in periods:
                ratio = anchor[s] * np.exp(expected[s])
                past = dict(K2=anchor[s], V={2: ratio}, F={4: encoded[s]})
                replay.append((past, target[s]))
            ref = second._fit(replay, 5, 2, 3)
            pred, coef = combine(current, h, 2, f, hist)
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            weights = ref[4:].reshape(3, 17)[state[16:], np.arange(17)]
            forecast = anchor[16:] * np.exp(expected[16:] * weights)
            np.testing.assert_allclose(pred, forecast, rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    print(f"15 designs, cold and fitted forecasts, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
