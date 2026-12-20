"""Third wave, independent reconstruction with leave-one-out market signals."""

import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
    from independent import solve


def _pos(a):
    return (a > 1e-10).astype(np.intp)


def _sign(a):
    return _pos(a) - _pos(-a)


def _peers(v):
    """Middle pair of each 16-name sample after removing the current name."""
    a = np.abs(v)
    ranked = np.partition(a, (7, 8, 9), axis=1)
    left, middle, right = np.split(ranked[:, 7:10], 3, axis=1)
    lower = np.where(a <= left, middle, left)
    upper = np.where(a <= middle, right, middle)
    vote = _sign(v)
    return (lower + upper) / 2, np.sign(vote.sum(axis=1, keepdims=True) - vote)


def design(x, h, j, f):
    if h not in (1, 5, 22) or f not in range(5):
        raise ValueError("invalid horizon or specification")
    base = x["J2"] if h == 22 else x["K2"]
    v = np.log(x["V"][j] / base)
    if v.ndim != 2 or v.shape[1] != 17:
        raise ValueError("expected 17 names per date")
    if h == 5:
        p = np.log(x["V"][24] / base)
        amplitude, majority = _peers(v)
        signed = _sign(p) * amplitude
        direction = majority * np.abs(p)
        z = (signed, direction, p + signed / 2, p + direction / 2,
             p + majority * amplitude / 2)[f]
        t = v * p
    else:
        if h == 1:
            d = np.log(x["V"][23] / base)
            z = second._market(d) + (v - second._market(v)) / 2
        else:
            z = np.log(x["V"][24] / base) + v / 2
        if "R2" in x:
            factors = x["R2"]
        else:
            if __package__:
                from .pathdata import lag
            else:
                from pathdata import lag
            factors = lag(x["s"], True)
        path, flipped, drawdown, _, aggregate = factors
        t = (path, flipped, drawdown - np.tanh(1.), aggregate, x["F"][4])[f]
    return base, z, _pos(z) + _pos(t)


def combine(x, h, j, f, hist):
    """Shrink personalized weights toward state weights for h1 and h22."""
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
        prior = np.repeat(coef[1:4], 17)
        personal = level(labels, 1, prior)
        coef[4:] = personal if h == 5 else (prior + personal) / 2
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    """Verify peer deletion, all signals, and shrinkage on synthetic data."""
    rng = np.random.default_rng(1734)
    shape = 31, 17
    raw = rng.integers(-8, 9, size=shape) / 8
    raw[0] = np.arange(-8, 9) / 8
    raw[1] = 0
    raw[2, :5] = [1e-10, 1.1e-10, 0, -1.1e-10, -1e-10]
    votes = np.where(np.abs(raw) > 1e-10, np.sign(raw), 0)
    e = np.column_stack([np.median(np.abs(np.delete(raw, i, 1)), axis=1) for i in range(17)])
    majority = np.column_stack([np.sign(np.delete(votes, i, 1).sum(axis=1)) for i in range(17)])
    actual, ballot = _peers(raw)
    np.testing.assert_array_equal(actual, e)
    np.testing.assert_array_equal(ballot, majority)

    # Use exactly representable log inputs for expected thresholds after exp/log.
    raw[2] = 0
    e[2] = majority[2] = 0
    p = rng.integers(-8, 9, size=shape) / 8
    d = rng.integers(-8, 9, size=shape) / 8
    k = rng.lognormal(size=shape)
    sources = rng.lognormal(size=(25, *shape))
    sources[2], sources[23], sources[24] = k * np.exp(raw), k * np.exp(d), k * np.exp(p)
    factors = rng.choice([np.nan, 0, -1e-10, 1e-10, -1, 1], size=(10, *shape))
    factors[2, :, 3:6] = np.tanh(1.) + np.array([0., 0.5e-10, 2e-10])
    bank = dict(K2=k, J2=k * np.exp(0.125), V=sources, F=factors[5:], R2=factors[:5])
    target = k * rng.lognormal(size=shape)
    target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1

    def batch(rows):
        return {key: value[..., rows, :] for key, value in bank.items()}

    periods = (slice(9), slice(9, 24))
    hist = [(batch(s), target[s]) for s in periods]
    current = batch(slice(24, None))
    path = (factors[0], factors[1], factors[2] > np.tanh(1.) + 1e-10, factors[4], factors[9])
    peers = (np.sign(p) * e, majority * np.abs(p), p + np.sign(p) * e / 2,
             p + majority * np.abs(p) / 2, p + e * majority / 2)
    worst = 0
    for h in (1, 5, 22):
        for f in range(5):
            anchor, z, group = design(bank, h, 2, f)
            assert anchor is bank["J2" if h == 22 else "K2"]
            if h == 1:
                direction = raw / 2 + np.mean(d - raw / 2, axis=1, keepdims=True)
            elif h == 5:
                direction = peers[f]
            else:
                direction = p + raw / 2 - 0.1875
            t = raw * p if h == 5 else path[f]
            state = (direction > 1e-10).astype(int) + (t > 1e-10)
            np.testing.assert_array_equal(group, state)
            np.testing.assert_allclose(z, direction, atol=1e-14)
            cold, zero = combine(current, h, 2, f, [])
            np.testing.assert_array_equal(cold, anchor[24:])
            np.testing.assert_array_equal(zero, np.zeros(55))

            # Encode the known direction and state for second's unrestricted fit.
            replay = []
            encoded = np.choose(state, [-1., 1., 0.])
            for s in periods:
                ratio = anchor[s] * np.exp(direction[s])
                past = dict(K2=anchor[s], V={2: ratio}, F={4: encoded[s]})
                replay.append((past, target[s]))
            ref = second._fit(replay, 5, 2, 3)
            if h in (1, 22):
                by_name = ref[4:].reshape(3, 17)
                by_name[:] = (by_name + ref[1:4, None]) / 2
            pred, coef = combine(current, h, 2, f, hist)
            worst = max(worst, np.max(np.abs(coef - ref)))
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            weights = ref[4:].reshape(3, 17)[state[24:], np.arange(17)]
            forecast = anchor[24:] * np.exp(direction[24:] * weights)
            np.testing.assert_allclose(pred, forecast, rtol=1e-12)
    print(f"15 designs, peer medians and votes, cold and fitted forecasts, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
