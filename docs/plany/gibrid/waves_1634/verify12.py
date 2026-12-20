"""Independent twelfth wave with settlement-adjusted directions."""

import numpy as np

if __package__:
    from . import second, verify9, verify11
    from .independent import solve
else:
    import second
    import verify9
    import verify11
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
    recent, extended = (a - short) / 5, (w - long) / 22
    t = (recent, extended, recent - extended, recent + short / 5, recent - short / 5)[f]
    profile = v - second._market(v)
    direction = np.log(x["V"][23 if h == 1 else 24] / base)
    if h == 1:
        z = second._market(direction) + profile / 2 + t
        group = np.where(t > 1e-10, 2, _pos(z))
    else:
        z = direction + (profile if h == 5 else v) / 2 + t
        group = _pos(t) + _pos(profile if h == 5 else z)
    return base, z, group


def _quarters(hist, h, j, f):
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = design(past, h, j, f)
            yield second._labels(group)[valid], target[valid] / anchor[valid], direction[valid]


def attenuation(hist, h, j, f):
    """Empty history has no fit. Empty cells within a history retain their prior."""
    if not hist:
        return np.zeros(51)
    return verify11._retention(_quarters(hist, h, j, f))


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
        coef[4:] = personal * verify11._retention(training)
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(2334)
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
    current["DUE"] = (np.full(shape, -1), np.zeros(shape))
    worst = 0.
    for h in (1, 5, 22):
        for f in range(5):
            replay, scores = [], []
            np.testing.assert_array_equal(attenuation([], h, 2, f), np.zeros(51))
            for block, y in hist:
                base, z, group = design(block, h, 2, f)
                idx, facts = block["DUE"]
                q = np.zeros(shape)
                rows, names = np.nonzero(idx >= 0)
                r = facts[rows, names] / base[idx[rows, names], names]
                q[rows, names] = np.tanh(np.log(r) / 2)
                a = np.array([q[max(0, i-4):i+1].sum(axis=0) for i in range(31)]) / 5
                w = np.array([q[max(0, i-21):i+1].sum(axis=0) for i in range(31)]) / 22
                c = a - a.mean(axis=1, keepdims=True)
                long = w - w.mean(axis=1, keepdims=True)
                t = (c, long, c - long, a, 2*c - a)[f]
                _, original, _ = verify11.design(block, h, 2, f)
                expected = original + t
                v = np.log(block["V"][2] / base)
                u = v - v.mean(axis=1, keepdims=True)
                state = ((u if h == 5 else expected) > 1e-10).astype(int)
                if h == 1:
                    state[t > 1e-10] = 2
                else:
                    state += t > 1e-10
                np.testing.assert_array_equal(group, state)
                np.testing.assert_allclose(z, expected, atol=1e-14)
                values = np.where(y > 0, expected * (y / base - 1), 0.)
                scores.append(np.concatenate([np.where(state == i, values, 0.).sum(axis=0)
                                              for i in range(3)]))
                encoded = np.choose(state, [-1., 1., 0.])
                replay.append((dict(K2=base, V={2: base*np.exp(expected)}, F={4: encoded}), y))
            factor = (1 + np.abs(np.sum(scores, axis=0))) / (1 + np.abs(scores).sum(axis=0))
            np.testing.assert_allclose(attenuation(hist, h, 2, f), factor, atol=1e-14, rtol=0)
            ref = second._fit(replay, 5, 2, 3)
            ref[4:] *= factor
            pred, coef = combine(current, h, 2, f, hist)
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            anchor, z, group = verify11.design(current, h, 2, f)
            np.testing.assert_array_equal(design(current, h, 2, f)[1], z)
            weights = ref[4:].reshape(3, 17)[group, np.arange(17)]
            np.testing.assert_allclose(pred, anchor * np.exp(z * weights), rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    print(f"PASS 15 designs, 3 quarters, absent settlements, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
