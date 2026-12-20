"""Independent sixth wave, with a release-only fallback on the first quarter."""

import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
    from independent import solve


def _pos(a):
    return (a > 1e-10).astype(np.intp)


def _inputs(x):
    if "R2" in x:
        path = x["R2"]
    else:
        if __package__:
            from .pathdata import lag
        else:
            from pathdata import lag
        path = lag(x["s"], True)
    if "CL" in x:
        clock = x["CL"]
    else:
        if __package__:
            from .clockdata import lag
        else:
            from clockdata import lag
        clock = lag(x["s"], True)
    return path, clock


def _training_design(x, h, j, f):
    if h not in (1, 5, 22) or f not in range(5):
        raise ValueError("invalid horizon or specification")
    base = x["V"][j]
    k = np.log(x["J2" if h == 22 else "K2"] / base)
    if k.ndim != 2 or k.shape[1] != 17:
        raise ValueError("expected 17 names per date")
    (trend, _, drawdown, _, total), (early, _, common) = _inputs(x)
    if h == 1:
        d = np.log(x["V"][23] / base)
        z = second._market(d) + (k - second._market(k))
        t = (drawdown - np.tanh(1.), early, total, trend, common)[f]
        state = np.where(t > 1e-10, 2, _pos(z))
    else:
        p = np.log(x["V"][24] / base)
        if h == 5:
            z = k + (p - second._market(p)) / 2
            t = (k - second._market(k), p, k * p, early, trend)[f]
        else:
            z = k + p / 2
            t = (total, drawdown - np.tanh(1.), common, early, trend * early)[f]
        state = _pos(z) + _pos(t)
    return base, z, state


def design(x, h, j, f):
    base, z, state = _training_design(x, h, j, f)
    if x["s"][0] < np.datetime64("2015-04-01"):
        base = x["J2" if h == 22 else "K2"]
    return base, z, state


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    coef = np.zeros(55)
    training = []
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = _training_design(past, h, j, f)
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
    rng = np.random.default_rng(1884)
    shape = 24, 17
    a, b, mean_d = rng.integers(-4, 5, size=(3, 24, 1)) / 8
    u = np.array([rng.permutation(17) - 8 for _ in range(24)]) / 16
    q = np.flip(u, axis=1)
    k, p = a + u, b + q
    sources = rng.lognormal(size=(25, *shape))
    anchor = sources[2]
    sources[23] = anchor * np.exp(mean_d + u)
    sources[24] = anchor * np.exp(p)
    path = rng.uniform(-1, 1, (5, *shape))
    path[2, :, 3] = np.tanh(1.)
    clock = rng.choice([np.nan, 0, -1e-10, 1e-10, -.5, .5], size=(3, *shape))
    bank = dict(K2=anchor * np.exp(k), J2=anchor * np.exp(k + .25),
                V=sources, R2=path, CL=clock)
    target = anchor * rng.lognormal(size=shape)
    target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1

    def batch(rows, start):
        x = {key: value[..., rows, :] for key, value in bank.items()}
        x["s"] = np.datetime64(start) + np.arange(len(x["K2"]))
        return x

    cold = batch(slice(16), "2015-01-05")
    current = batch(slice(16, None), "2015-04-01")
    worst = 0.
    for h in (1, 5, 22):
        for f in range(5):
            high = path[2] > np.tanh(1.) + 1e-10
            if h == 1:
                z = mean_d + u
                t = (high, clock[0], path[4], path[0], clock[2])[f]
            elif h == 5:
                z = k + q / 2
                t = (u, p, k * p, clock[0], path[0])[f]
            else:
                z = k + .25 + p / 2
                t = (path[4], high, clock[2], clock[0], path[0] * clock[0])[f]
            state = (z > 0).astype(int)
            if h == 1:
                state[t > 1e-10] = 2
            else:
                state += t > 1e-10
            fallback = cold["J2" if h == 22 else "K2"]
            for block, sl, expected in ((cold, slice(16), fallback),
                                        (current, slice(16, None), anchor[16:])):
                base, direction, group = design(block, h, 2, f)
                np.testing.assert_array_equal(base, expected)
                np.testing.assert_allclose(direction, z[sl], atol=1e-14)
                np.testing.assert_array_equal(group, state[sl])
            first, zero = combine(cold, h, 2, f, [])
            np.testing.assert_array_equal(first, fallback)
            np.testing.assert_array_equal(zero, np.zeros(55))
            pred, coef = combine(current, h, 2, f, [(cold, target[:16])])
            replay = dict(K2=anchor[:16], V={2: anchor[:16] * np.exp(z[:16])},
                          F={4: np.choose(state[:16], [-1., 1., 0.])})
            ref = second._fit([(replay, target[:16])], 5, 2, 3)
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            weights = ref[4:].reshape(3, 17)[state[16:], np.arange(17)]
            np.testing.assert_allclose(pred, anchor[16:] * np.exp(z[16:] * weights), rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    print(f"15 designs, cold release, Q1 fit and Q2 forecast, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
