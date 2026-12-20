"""Independent tenth wave with per-quarter agreement constraints."""

import numpy as np

if __package__:
    from . import second, verify9
    from .independent import solve
else:
    import second
    import verify9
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
    q = np.zeros_like(v)
    # tanh(log(y/A)/2) equals (y-A)/(y+A) for positive y and A.
    q[ready] = (observed - reference) / (observed + reference)
    a, w = verify9._rolling(q, 5), verify9._rolling(q, 22)
    short, long = second._market(a), second._market(w)
    t = (short, a - short, long, w - long, short - 5 * long / 22)[f]
    profile = v - second._market(v)
    direction = np.log(x["V"][23 if h == 1 else 24] / base)
    if h == 1:
        z = second._market(direction) + profile / 2
        group = np.where(t > 1e-10, 2, _pos(z))
    else:
        z = direction + (profile if h == 5 else v) / 2
        group = _pos(t) + _pos(profile if h == 5 else z)
    return base, z, group


def _quarters(hist, h, j, f):
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = design(past, h, j, f)
            yield second._labels(group)[valid], target[valid] / anchor[valid], direction[valid]


def _agreement(quarters):
    positive = np.zeros(51, bool)
    negative = np.zeros(51, bool)
    for labels, ratio, z in quarters:
        sums = np.zeros(51)
        np.add.at(sums, labels, z * (ratio - 1))
        positive |= sums > 1e-9
        negative |= sums < -1e-9
    return positive.astype(int) - negative.astype(int)


def signs(hist, h, j, f):
    return _agreement(_quarters(hist, h, j, f))


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    training = list(_quarters(hist, h, j, f))
    coef = np.zeros(55)
    if training:
        labels, ratio, log_change = (np.concatenate(part) for part in zip(*training))
        weights = np.ones_like(ratio)

        def level(group, strength, prior):
            return solve(group, ratio, log_change, weights, -1, 1, np.full(prior.size, strength), prior)

        coef[:1] = level(np.zeros_like(labels), 17, np.zeros(1))
        coef[1:4] = level(labels // 17, 17, np.full(3, coef[0]))
        personal = level(labels, 1, np.repeat(coef[1:4], 17))
        coef[4:] = np.where(personal * _agreement(training) > 0, personal, 0.)
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(2234)
    shape = 31, 17
    labels = np.arange(6)
    ratio = np.full(6, 2.)
    quarters = [(labels, ratio, np.array([1., -1., 1., 0., 1e-9, -1e-9])),
                (labels, ratio, np.array([0., 0., -1., 0., 1e-10, 0.]))]
    np.testing.assert_array_equal(_agreement(quarters)[:6], [1, -1, 0, 0, 0, 0])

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
        for f in range(5):
            replay, scores = [], []
            np.testing.assert_array_equal(signs([], h, 2, f), np.zeros(51))
            for block, y in hist:
                base, z, group = design(block, h, 2, f)
                idx, facts = block["DUE"]
                q = np.zeros(shape)
                rows, names = np.nonzero(idx >= 0)
                r = facts[rows, names] / base[idx[rows, names], names]
                q[rows, names] = np.tanh(np.log(r) / 2)
                a = np.array([q[max(0, i-4):i+1].sum(axis=0) for i in range(31)])
                w = np.array([q[max(0, i-21):i+1].sum(axis=0) for i in range(31)])
                short, long = a.mean(axis=1, keepdims=True), w.mean(axis=1, keepdims=True)
                t = (short, a-short, long, w-long, short-5*long/22)[f]
                v = np.log(block["V"][2] / base)
                u = v - v.mean(axis=1, keepdims=True)
                p = np.log(block["V"][24] / base)
                d = np.log(block["V"][23] / base)
                raw = {1: d.mean(axis=1, keepdims=True)+u/2, 5: p+u/2, 22: p+v/2}[h]
                expected = ((u if h == 5 else raw) > 1e-10).astype(int)
                if h == 1:
                    expected = np.where(t > 1e-10, 2, expected)
                else:
                    expected += t > 1e-10
                np.testing.assert_array_equal(group, expected)
                np.testing.assert_allclose(z, raw, atol=1e-14)
                values = np.where(y > 0, raw * (y / base - 1), 0.)
                scores.append(np.concatenate([np.where(expected == i, values, 0.).sum(axis=0)
                                              for i in range(3)]))
                encoded = np.choose(expected, [-1., 1., 0.])
                replay.append((dict(K2=base, V={2: base*np.exp(raw)}, F={4: encoded}), y))
            agree = np.array([1 if max(col) > 1e-9 and min(col) >= -1e-9 else
                              -1 if min(col) < -1e-9 and max(col) <= 1e-9 else 0
                              for col in zip(*scores)])
            np.testing.assert_array_equal(signs(hist, h, 2, f), agree)
            ref = second._fit(replay, 5, 2, 3)
            ref[4:] = np.clip(ref[4:], np.minimum(agree, 0), np.maximum(agree, 0))
            pred, coef = combine(current, h, 2, f, hist)
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            anchor, z, group = design(current, h, 2, f)
            weights = ref[4:].reshape(3, 17)[group, np.arange(17)]
            np.testing.assert_allclose(pred, anchor * np.exp(z * weights), rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    print(f"PASS 15 designs, 3 quarterly signs, strict thresholds, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
