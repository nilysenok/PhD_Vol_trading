"""Fourth wave, independent reconstruction with one weight per quarter."""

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
    base = x["J2"] if h == 22 else x["K2"]
    v = np.log(x["V"][j] / base)
    if v.ndim != 2 or v.shape[1] != 17:
        raise ValueError("expected 17 names per date")
    mean = second._market(v)
    u = v - mean
    if h == 1:
        d = np.log(x["V"][23] / base)
        z = second._market(d) + u / 2
        if "R2" in x:
            path = x["R2"]
        else:
            if __package__:
                from .pathdata import lag
            else:
                from pathdata import lag
            path = lag(x["s"], True)
        _, _, drawdown, reverse, aggregate = path
        t = (drawdown - np.tanh(1.), drawdown - np.tanh(.5),
             drawdown - np.tanh(1.5), drawdown - reverse, -aggregate)[f]
        state = np.where(t > 1e-10, 2, _pos(z))
    else:
        p = np.log(x["V"][24] / base)
        if h == 5:
            d = np.log(x["V"][23] / base)
            sign = _pos(v * p) - _pos(-v * p)
            z = p + (u, u * sign, v, mean, v - d)[f] / 2
            state = _pos(p) + _pos(u)
        else:
            z = p + v / 2
            t = (p - second._market(p), u, v - p, p * u, v * p)[f]
            state = _pos(z) + _pos(t)
    return base, z, state


def _weight(r, z):
    denominator = np.abs((r - 1) * z).sum()
    return min(1., np.abs(z).sum() / denominator) if denominator else 1.


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    coef = np.zeros(55)
    training = []
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = design(past, h, j, f)
            r, change = target[valid] / anchor[valid], direction[valid]
            w = np.full(r.size, _weight(r, change))
            training.append((second._labels(group)[valid], r, change, w))
    if training:
        labels, ratio, log_change, weights = (np.concatenate(part) for part in zip(*training))

        def level(group, strength, prior):
            return solve(group, ratio, log_change, weights, -1, 1, np.full(prior.size, strength), prior)

        coef[:1] = level(np.zeros_like(labels), 17, np.zeros(1))
        coef[1:4] = level(labels // 17, 17, np.full(3, coef[0]))
        coef[4:] = level(labels, 1, np.repeat(coef[1:4], 17))
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(1784)
    shape = 24, 17
    k = rng.lognormal(size=shape)
    a, b = rng.integers(-4, 5, size=(2, 24, 1)) / 8
    u = np.array([rng.permutation(17) - 8 for _ in range(24)]) / 16
    p = rng.integers(-4, 5, size=shape) / 8
    d = b + np.flip(u, axis=1)
    v = a + u
    sources = rng.lognormal(size=(25, *shape))
    sources[2], sources[23], sources[24] = k * np.exp(v), k * np.exp(d), k * np.exp(p)
    path = rng.uniform(-1, 1, (5, *shape))
    path[2, :, :3] = np.tanh([1., .5, 1.5])
    path[2, :, 3] = np.nan
    bank = dict(K2=k, J2=k * np.exp(0.125), V=sources, R2=path)
    intervals = [slice(7), slice(7, 16)]

    def batch(rows):
        return {key: value[..., rows, :] for key, value in bank.items()}

    assert _weight(np.ones(2), np.ones(2)) == 1.
    assert _weight(np.array([2., 4.]), np.array([1., -3.])) == .4
    worst = 0
    for h in (1, 5, 22):
        anchor = k if h != 22 else bank["J2"]
        y = anchor.copy()
        y[7:] *= 5
        y[::3, 5], y[1::3, 5], y[2::3, 5] = 0, np.nan, -1
        hist = [(batch(s), y[s]) for s in intervals]
        for f in range(5):
            base, z, group = design(bank, h, 2, f)
            assert base is anchor
            if h == 1:
                direction = b + u / 2
                cutoff = (*np.tanh([1., .5, 1.5]), path[3])[f] if f < 4 else 0
                event = path[2] > cutoff + 1e-10 if f < 4 else path[4] < -1e-10
                state = np.where(event, 2, (direction > 1e-10).astype(int))
            elif h == 5:
                direction = p + (u, u * np.sign(v*p), v, a, v-d)[f] / 2
                state = (p > 0).astype(int) + (u > 0)
            else:
                direction = p + v/2 - .1875
                t = (p - p.mean(axis=1, keepdims=True), u, v-p,
                     (p-.125)*u, (v-.125)*(p-.125))[f]
                state = (direction > 0).astype(int) + (t > 1e-10)
            np.testing.assert_array_equal(group, state)
            np.testing.assert_allclose(z, direction, atol=1e-14)
            pred, coef = combine(batch(slice(16, None)), h, 2, f, hist)
            grid = coef[4:].reshape(3, 17)
            selected = grid[state[16:], np.arange(17)]
            np.testing.assert_allclose(pred, anchor[16:] * np.exp(direction[16:] * selected))
            # The first quarter has r=1, the second has r=5, hence weights 1 and 1/4.
            weights = np.where(np.arange(24)[:, None] < 7, 1., .25)
            for idx, value in enumerate(coef):
                take = (y > 0) & (np.arange(24)[:, None] < 16)
                prior = 0.
                if 1 <= idx < 4:
                    take &= state == idx-1
                    prior = coef[0]
                if idx >= 4:
                    regime, name = divmod(idx-4, 17)
                    take &= (state == regime) & (np.arange(17) == name)
                    prior = coef[1+regime]
                forecast = anchor * np.exp(value * direction)
                slope = (direction * weights * (1 - y / forecast))[take].sum()
                slope += (17 if idx < 4 else 1) * (value - prior)
                error = abs(value - np.clip(value - slope, -1, 1))
                assert error < 1e-10
                worst = max(worst, error)
    print(f"15 designs, two quarter weights, max KKT residual {worst:.3g}")


if __name__ == "__main__":
    _check()
