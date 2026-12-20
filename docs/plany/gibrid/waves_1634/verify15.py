"""Independent fifteenth wave with peer counts and a personal state shift."""

import numpy as np

if __package__:
    from . import second, verify13, verify14
    from .independent import solve
else:
    import second
    import verify13
    import verify14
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
    if "DUE" in x:
        idx, facts = x["DUE"]
    else:
        if __package__:
            from .settlement import due
        else:
            from settlement import due
        idx, facts = due(x["s"], h, True)
    if idx.shape != base.shape or facts.shape != base.shape or idx.dtype.kind not in "iu":
        raise ValueError("invalid settlement arrays")
    if np.any((idx < -1) | (idx >= np.arange(len(base))[:, None])):
        raise ValueError("settlements must refer to earlier rows of this block")
    ready = idx >= 0
    observed = facts[ready]
    if not (np.isfinite(observed) & (observed > 0)).all():
        raise ValueError("invalid settlement value")
    reference = base[idx[ready], np.nonzero(ready)[1]]
    ratio = np.ones_like(v)
    ratio[ready] = observed / reference
    profile = v - second._market(v)
    t = verify13._signals(ratio, ready)[f] + np.tanh(2 * profile)
    direction = np.log(x["V"][23 if h == 1 else 24] / base)
    if h == 1:
        z = second._market(direction) + profile / 2
        state = np.where(t > 1e-10, 2, _pos(z))
    else:
        z = direction + (profile if h == 5 else v) / 2
        state = _pos(t) + _pos(profile if h == 5 else z)
    return base, z, state


def _quarters(hist, h, j, f):
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = design(past, h, j, f)
            yield second._labels(group)[valid], target[valid] / anchor[valid], direction[valid]


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    quarters = list(_quarters(hist, h, j, f))
    coef = np.zeros(55)
    if quarters:
        labels, ratio, change = (np.concatenate(part) for part in zip(*quarters))
        weight = np.ones_like(ratio)

        def level(group, penalty, prior):
            return solve(group, ratio, change, weight, -1, 1, penalty, prior)

        coef[:1] = level(np.zeros_like(labels), np.array([17.]), np.zeros(1))
        coef[1:4] = level(labels // 17, np.full(3, 17.), np.full(3, coef[0]))
        prior = np.repeat(coef[1:4], 17)
        coef[4:] = level(labels, verify14._penalties(quarters, prior), prior)
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(2484)
    shape = 31, 17

    def batch():
        idx = np.maximum(-1, np.arange(31)[:, None] - rng.integers(1, 8, size=shape))
        idx[rng.uniform(size=shape) < .15] = -1
        facts = np.where(idx >= 0, rng.lognormal(size=shape), 0.)
        return dict(V=rng.lognormal(size=(25, *shape)), K2=rng.lognormal(size=shape),
                    J2=rng.lognormal(size=shape), DUE=(idx, facts))

    hist = [(batch(), rng.lognormal(size=shape)) for _ in range(3)]
    for _, target in hist:
        target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1
    current = batch()
    worst = 0.
    for h in (1, 5, 22):
        baseline = current["J2" if h == 22 else "K2"]
        log_v = np.log(current["V"][2]) - np.log(baseline)
        u = log_v - log_v.mean(axis=1, keepdims=True)
        correction = 1 - 2 / (1 + np.exp(4 * u))
        rows, actual = current["DUE"]
        ratios = actual / np.take_along_axis(baseline, np.maximum(rows, 0), axis=0)
        signals = np.zeros((5, *shape))
        for day in range(31):
            sample = ratios[max(0, day-4):day+1]
            for name in range(17):
                peers = np.delete(sample, name, axis=1)
                peers = peers[peers > 0]
                if peers.size:
                    spread = (peers > 1+1e-10).mean() - (peers < 1-1e-10).mean()
                    high = (peers > 2+1e-10).mean()
                    tail = high - (peers < .5-1e-10).mean()
                    signals[:, day, name] = (spread, tail, 4*high-1, 2*spread-tail, spread+tail)
        for f in range(5):
            anchor, z, state = design(current, h, 2, f)
            _, previous, _ = verify13.design(current, h, 2, f)
            np.testing.assert_array_equal(z, previous)
            expected = ((u if h == 5 else z) > 1e-10).astype(int)
            event = signals[f] + correction > 1e-10
            if h == 1:
                expected[event] = 2
            else:
                expected += event
            np.testing.assert_array_equal(state, expected)
            cold, zero = combine(current, h, 2, f, [])
            np.testing.assert_array_equal(cold, anchor)
            np.testing.assert_array_equal(zero, np.zeros(55))
            pred, coef = combine(current, h, 2, f, hist)
            weights = coef[4:].reshape(3, 17)[state, np.arange(17)]
            np.testing.assert_allclose(pred, anchor * np.exp(z * weights), rtol=1e-12)
            training = [(*design(x, h, 2, f), y) for x, y in hist]
            for idx, value in enumerate(coef):
                prior = coef[1 + (idx-4)//17] if idx >= 4 else (coef[0] if idx else 0.)
                penalty = 1. if idx >= 4 else 17.
                slope = 0.
                for base, direction, group, y in training:
                    take = y > 0
                    if 1 <= idx < 4:
                        take &= group == idx-1
                    if idx >= 4:
                        regime, name = divmod(idx-4, 17)
                        take &= (group == regime) & (np.arange(17) == name)
                    t = direction[take]
                    if idx >= 4:
                        score = t * (1 - y[take] / (base[take] * np.exp(prior*t)))
                        penalty += score.sum()**2
                    slope += (t * (1 - y[take] / (base[take] * np.exp(value*t)))).sum()
                slope += penalty * (value - prior)
                error = abs(value - np.clip(value - slope, -1, 1))
                assert error < 1e-10
                worst = max(worst, error)
    print(f"PASS 15 designs, profile adjustment, quarterly penalties, max KKT residual {worst:.3g}")


if __name__ == "__main__":
    _check()
