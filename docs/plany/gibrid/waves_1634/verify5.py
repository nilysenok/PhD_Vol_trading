"""Independent clock-state design and date-weighted historical QLIKE check."""
import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
    from independent import solve


def design(x, h, j, f):
    if h not in (1, 5, 22) or f not in range(5):
        raise ValueError("invalid horizon or specification")
    base = x["J2"] if h == 22 else x["K2"]
    v = np.log(x["V"][j] / base)
    if v.ndim != 2 or v.shape[1] != 17:
        raise ValueError("expected 17 names per date")
    if "CL" in x:
        signals = x["CL"]
    else:
        if __package__:
            from .clockdata import lag
        else:
            from clockdata import lag
        signals = lag(x["s"], True)
    if signals.shape != (3, *v.shape):
        raise ValueError("expected three aligned clock signals")
    a, b, c = signals
    event = (a, b, c, a-b, a-c)[f] > 1e-10
    u = v - second._market(v)
    if h == 1:
        d = np.log(x["V"][23] / base)
        z = second._market(d) + u / 2
        group = np.where(event, 2, (z > 1e-10).astype(np.intp))
    else:
        p = np.log(x["V"][24] / base)
        z = p + (u if h == 5 else v) / 2
        group = event.astype(np.intp) + ((u if h == 5 else z) > 1e-10)
    return base, z, group


def _sample(past, target, h, j, f):
    anchor, direction, state = design(past, h, j, f)
    row, name = np.nonzero(target > 0)
    ratio = target[row, name] / anchor[row, name]
    z = direction[row, name]
    total = np.bincount(row, weights=np.abs(z))
    slope = np.bincount(row, weights=np.abs((ratio-1)*z))
    # Divide only for active caps. This also handles empty days and zero slopes.
    weights = np.divide(total, slope, out=np.ones_like(slope), where=slope > total)
    return 17*state[row, name] + name, ratio, z, weights[row]


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    coef = np.zeros(55)
    data = [_sample(past, y, h, j, f) for past, y in hist if (y > 0).any()]
    if data:
        labels, ratio, step, weights = (np.concatenate(part) for part in zip(*data))

        def fit(ids, penalty, prior):
            return solve(ids, ratio, step, weights, -1, 1, np.full(prior.size, penalty), prior)

        coef[:1] = fit(np.zeros_like(labels), 17, np.zeros(1))
        coef[1:4] = fit(labels // 17, 17, np.full(3, coef[0]))
        coef[4:] = fit(labels, 1, np.repeat(coef[1:4], 17))
    selected = coef[4:].reshape(3, 17)[state, np.arange(17)]
    return base * np.exp(z*selected), coef


def _check():
    """Compare all 55 optima to original-coordinate derivatives with scalar daily weights."""
    rng = np.random.default_rng(1834)
    shape = 31, 17
    k = rng.lognormal(size=shape)
    mean, market = rng.integers(-4, 5, (2, 31, 1)) / 8
    u = np.array([rng.permutation(17)-8 for _ in range(31)]) / 16
    p = rng.integers(-4, 5, shape) / 8
    v = mean + u
    sources = rng.lognormal(size=(25, *shape))
    sources[2] = k*np.exp(v)
    sources[23] = k*np.exp(market - u)
    sources[24] = k*np.exp(p)
    clock = rng.choice([-1., 0., 1e-10, 2e-10, 1., np.nan], (3, *shape))
    x = dict(K2=k, J2=k*np.exp(.125), V=sources, CL=clock)
    signal = [*clock, clock[0]-clock[1], clock[0]-clock[2]]
    periods = [slice(11), slice(11, 24)]

    def block(rows):
        return {key: a[..., rows, :] for key, a in x.items()}

    current = block(slice(24, None))
    biggest = 0.
    for h in (1, 5, 22):
        base = x["J2"] if h == 22 else k
        direction = {1: market + u/2, 5: p + u/2, 22: p + v/2 - .1875}[h]
        y = base * rng.lognormal(size=shape)
        y[::3] = base[::3]
        y[1::3] = 5*base[1::3]
        y[::3, 5], y[1::3, 5], y[2::3, 5] = 0., np.nan, -1.
        y[8] = np.nan
        valid = y > 0
        weights = np.ones((24, 1))
        for t in range(24):
            ok = valid[t]
            delta = direction[t, ok]
            slope = sum(abs(delta * (y[t, ok]/base[t, ok] - 1)))
            if slope:
                weights[t] = min(1., sum(abs(delta))/slope)
        np.testing.assert_allclose(weights[:2, 0], [1., .25])
        hist = [(block(s), y[s]) for s in periods]
        for f, t in enumerate(signal):
            active = (u if h == 5 else direction) > 1e-10
            on = t > 1e-10
            group = np.where(on, 2, active.astype(int)) if h == 1 else active.astype(int) + on
            anchor, z, state = design(x, h, 2, f)
            assert anchor is base
            np.testing.assert_allclose(z, direction, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(state, group)
            cold, zeros = combine(current, h, 2, f, [])
            np.testing.assert_array_equal(zeros, 0.)
            np.testing.assert_array_equal(cold, base[24:])
            pred, coef = combine(current, h, 2, f, hist)
            assert coef.shape == (55,) and abs(coef).max() <= 1
            by_name = coef[4:][17*group[24:] + np.arange(17)]
            np.testing.assert_allclose(pred, base[24:]*np.exp(by_name*direction[24:]), rtol=1e-12)
            for i, value in enumerate(coef):
                mask = valid[:24].copy()
                prior = 0.
                if 1 <= i < 4:
                    mask &= group[:24] == i-1
                    prior = coef[0]
                elif i >= 4:
                    state_id, name = divmod(i-4, 17)
                    mask &= (group[:24] == state_id) & (np.arange(17) == name)
                    prior = coef[1+state_id]
                fitted = base[:24]*np.exp(direction[:24]*value)
                derivative = (weights*direction[:24]*(1-y[:24]/fitted))[mask].sum()
                derivative += (17 if i < 4 else 1)*(value-prior)
                biggest = max(biggest, abs(value-np.clip(value-derivative, -1, 1)))
    assert biggest < 1e-10
    print(f"PASS 15 designs, 825 coefficients, daily caps, max KKT residual {biggest:.3g}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Requires assertions")
    _check()
