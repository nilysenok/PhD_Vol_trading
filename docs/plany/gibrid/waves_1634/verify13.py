"""Independent thirteenth wave with five-row peer event counts."""

import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
    from independent import solve


def _pos(a):
    return (a > 1e-10).astype(np.intp)


def _signals(r, ready):
    # First count by donor for each backward five-row window, then remove
    # each recipient's entire column, including their earlier observations.
    flags = np.stack((r > 1+1e-10, r < 1-1e-10, r > 2+1e-10, r < .5-1e-10, ready))
    counts = np.cumsum(flags & ready, axis=1)
    counts[:, 5:] -= counts[:, :-5].copy()
    up, down, high, low, n = counts.sum(axis=2, keepdims=True) - counts
    ordinary = up - down
    extremes = high - low
    values = np.stack((ordinary, extremes, 4*high-n, 2*ordinary-extremes, ordinary+extremes))
    return values / np.maximum(n, 1)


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
    t = _signals(ratio, ready)[f]
    direction = np.log(x["V"][23 if h == 1 else 24] / base)
    profile = v - second._market(v)
    if h == 1:
        z = second._market(direction) + profile / 2
    else:
        z = direction + (profile if h == 5 else v) / 2
    return base, z, _pos(z) + _pos(t)


def _quarters(hist, h, j, f):
    for past, target in hist:
        valid = target > 0
        if valid.any():
            anchor, direction, group = design(past, h, j, f)
            yield second._labels(group)[valid], target[valid] / anchor[valid], direction[valid]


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
        shared = np.repeat(coef[1:4], 17)
        personal = level(labels, 1, shared)
        coef[4:] = (shared + np.abs(shared) * personal) / (1 + np.abs(shared))
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(2384)
    shape = 31, 17

    def batch():
        idx = np.maximum(-1, np.arange(31)[:, None] - rng.integers(1, 8, size=shape))
        idx[rng.uniform(size=shape) < .15] = -1
        facts = np.where(idx >= 0, rng.lognormal(size=shape), 0.)
        return dict(V=rng.lognormal(size=(25, *shape)), K2=rng.lognormal(size=shape),
                    J2=rng.lognormal(size=shape), DUE=(idx, facts))

    def reference(r, ready):
        result = np.zeros((5, *shape))
        for day in range(31):
            values = np.where(ready, r, np.nan)[max(0, day-4):day+1]
            for name in range(17):
                peers = np.delete(values, name, axis=1)
                n = np.isfinite(peers).sum()
                if n:
                    u, l = (peers > 1+1e-10).sum(), (peers < 1-1e-10).sum()
                    e, k = (peers > 2+1e-10).sum(), (peers < .5-1e-10).sum()
                    result[:, day, name] = np.array([u-l, e-k, 4*e-n, 2*(u-l)-e+k, u+e-l-k])/n
        np.testing.assert_array_equal(_signals(r, ready), result)
        return result

    cases = rng.choice([.2, .5-1e-10, 1-1e-10, 1., 1+1e-10, 2+1e-10, 4.], size=shape)
    reference(cases, np.ones(shape, bool))
    past, current = batch(), batch()
    target = rng.lognormal(size=shape)
    target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1
    worst = 0.
    for h in (1, 5, 22):
        anchor = past["J2" if h == 22 else "K2"]
        idx, facts = past["DUE"]
        ratio = facts / np.take_along_axis(anchor, np.maximum(idx, 0), axis=0)
        signals = reference(ratio, idx >= 0)
        v = np.log(past["V"][2] / anchor)
        u = v - v.mean(axis=1, keepdims=True)
        d = np.log(past["V"][23] / anchor)
        p = np.log(past["V"][24] / anchor)
        z = {1: d.mean(axis=1, keepdims=True)+u/2, 5: p+u/2, 22: p+v/2}[h]
        for f, signal in enumerate(signals):
            expected = (z > 1e-10).astype(int) + (signal > 1e-10)
            a, raw, state = design(past, h, 2, f)
            assert a is anchor
            np.testing.assert_array_equal(state, expected)
            np.testing.assert_allclose(raw, z, atol=1e-14)
            replay = dict(K2=anchor, V={2: anchor*np.exp(z)},
                          F={4: np.choose(expected, [-1., 1., 0.])})
            ref = second._fit([(replay, target)], 5, 2, 3)
            shared = ref[1:4, None]
            personal = ref[4:].reshape(3, 17)
            personal[:] = shared + (personal-shared) * (np.abs(shared) / (1 + np.abs(shared)))
            pred, coef = combine(current, h, 2, f, [(past, target)])
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            base, direction, group = design(current, h, 2, f)
            weights = personal[group, np.arange(17)]
            np.testing.assert_allclose(pred, base * np.exp(direction * weights), rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    # Opposite individual deviations cancel at the state level.
    flat = dict(K2=np.ones(shape), V=np.ones((25, *shape)),
                DUE=(np.full(shape, -1), np.zeros(shape)))
    flat["V"][24] = 2.
    y = np.ones(shape)
    y[:, 0], y[:, 1] = .5, 1.5
    _, coef = combine(flat, 5, 2, 0, [(flat, y)])
    np.testing.assert_allclose(coef, 0., atol=1e-13)
    print(f"PASS 15 designs, peer counts, zero shared signal, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
