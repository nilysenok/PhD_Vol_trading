"""Independent ninth wave, using two absolute losses on each newly settled date."""

import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
    from independent import solve


def _pos(a):
    return (a > 1e-10).astype(np.intp)


def _advantage(base, other, idx, facts):
    if idx.shape != base.shape or facts.shape != base.shape or idx.dtype.kind not in "iu":
        raise ValueError("invalid settlement arrays")
    if np.any((idx < -1) | (idx >= np.arange(len(base))[:, None])):
        raise ValueError("settlements must refer to earlier rows of this block")
    ready = idx >= 0
    rows = idx[ready]
    names = np.nonzero(ready)[1]
    realized = facts[ready]
    if not (np.isfinite(realized) & (realized > 0)).all():
        raise ValueError("settled observations must be finite and positive")

    def loss(forecast):
        ratio = realized / forecast[rows, names]
        return (ratio - 1) - np.log(ratio)

    q = np.zeros(base.shape)
    q[ready] = loss(base) - loss(other)
    return q


def _rolling(q, width):
    padded = np.pad(q, ((width - 1, 0), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(padded, width, axis=0).sum(axis=-1)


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
    other = x["V"][23 if h == 1 else 24]
    q = _advantage(base, other, idx, facts)
    a, w = _rolling(q, 5), _rolling(q, 22)
    short, long = second._market(a), second._market(w)
    t = (short, a - short, long, w - long, short - 5 * long / 22)[f]
    profile = v - second._market(v)
    direction = np.log(other / base)
    if h == 1:
        z = second._market(direction) + profile / 2
        group = np.where(t > 1e-10, 2, _pos(z))
    else:
        z = direction + (profile if h == 5 else v) / 2
        group = _pos(t) + _pos(profile if h == 5 else z)
    return base, z, group


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    training = []
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = design(past, h, j, f)
            training.append((second._labels(group)[valid], target[valid] / anchor[valid],
                             direction[valid]))
    coef = np.zeros(55)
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
    rng = np.random.default_rng(2034)
    n = 36
    shape = n, 17

    def batch():
        idx = np.maximum(-1, np.arange(n)[:, None] - rng.integers(1, 8, size=shape))
        idx[rng.uniform(size=shape) < .15] = -1
        facts = np.where(idx >= 0, rng.lognormal(size=shape), 0.)
        return dict(V=rng.lognormal(size=(25, *shape)), K2=rng.lognormal(size=shape),
                    J2=rng.lognormal(size=shape), DUE=(idx, facts))

    def qlike(y, forecast):
        scale = forecast / y
        return np.log(scale) + 1 / scale - 1

    def reference(x, h):
        idx, facts = x["DUE"]
        base = x["J2" if h == 22 else "K2"]
        other = x["V"][23 if h == 1 else 24]
        q = np.zeros(shape)
        for day, i in zip(*np.nonzero(idx >= 0)):
            row, y = idx[day, i], facts[day, i]
            q[day, i] = qlike(y, base[row, i]) - qlike(y, other[row, i])
        np.testing.assert_allclose(_advantage(base, other, idx, facts), q, atol=1e-12)
        a = np.array([q[max(0, i-4):i+1].sum(axis=0) for i in range(n)])
        w = np.array([q[max(0, i-21):i+1].sum(axis=0) for i in range(n)])
        np.testing.assert_allclose(_rolling(q, 5), a, atol=1e-13)
        np.testing.assert_allclose(_rolling(q, 22), w, atol=1e-13)
        short, long = a.mean(axis=1, keepdims=True), w.mean(axis=1, keepdims=True)
        v = np.log(x["V"][2]) - np.log(base)
        u = v - v.mean(axis=1, keepdims=True)
        d = np.log(other) - np.log(base)
        z = {1: d.mean(axis=1, keepdims=True) + u / 2, 5: d + u / 2, 22: d + v / 2}[h]
        for f, signal in enumerate((short, a-short, long, w-long, short-5*long/22)):
            group = ((u if h == 5 else z) > 1e-10).astype(int)
            if h == 1:
                group = np.where(signal > 1e-10, 2, group)
            else:
                group += signal > 1e-10
            actual, direction, state = design(x, h, 2, f)
            np.testing.assert_array_equal(actual, base)
            np.testing.assert_array_equal(state, group)
            np.testing.assert_allclose(direction, z, atol=1e-14)
            yield base, z, group

    past, x = batch(), batch()
    target = rng.lognormal(size=shape)
    target[0, 0], target[1, 1], target[2, 2] = 0, np.nan, -1
    worst = 0.
    for h in (1, 5, 22):
        for f, (train, test) in enumerate(zip(reference(past, h), reference(x, h))):
            anchor, direction, state = train
            replay = dict(K2=anchor, V={2: anchor*np.exp(direction)},
                          F={4: np.choose(state, [-1., 1., 0.])})
            ref = second._fit([(replay, target)], 5, 2, 3)
            base, z, group = test
            cold, zero = combine(x, h, 2, f, [])
            np.testing.assert_array_equal(cold, base)
            np.testing.assert_array_equal(zero, np.zeros(55))
            pred, coef = combine(x, h, 2, f, [(past, target)])
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            weights = ref[4:].reshape(3, 17)[group, np.arange(17)]
            np.testing.assert_allclose(pred, base * np.exp(z * weights), rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    print(f"15 designs, two QLIKE losses, 5/22 windows, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
