"""Independent check for the sixteenth wave of within-block rank forecasts."""

import numpy as np

if __package__:
    from . import second
    from .independent import solve
else:
    import second
    from independent import solve


def _rank(values):
    """Smoothed mid-rank against at most 22 preceding rows of this block."""
    rounded = np.round(values, decimals=8)
    if not np.isfinite(rounded).all():
        raise ValueError("all forecast rows are required before the target mask")
    if len(rounded) == 0:
        return rounded
    padded = np.pad(rounded, ((22, 0), (0, 0)), constant_values=np.nan)
    history = np.lib.stride_tricks.sliding_window_view(padded, 23, axis=0)[..., :-1]
    less = (history < rounded[..., None]).sum(axis=-1)
    at_most = (history <= rounded[..., None]).sum(axis=-1)
    n = np.minimum(np.arange(len(values)), 22)[:, None]
    return (1 + less + at_most) / (2 * (n + 1))


def design(x, h, j, f):
    if h not in (1, 5, 22) or f not in range(5):
        raise ValueError("invalid horizon or specification")
    base = x["J2" if h == 22 else "K2"]
    v = np.log(x["V"][j] / base)
    if v.ndim != 2 or v.shape[1] != 17:
        raise ValueError("expected 17 names per date")
    u = v - second._market(v)
    q = _rank(u)
    if h == 1:
        d = np.log(x["V"][23] / base)
        signal = d.mean(axis=1, keepdims=True)
        r = np.broadcast_to(_rank(signal), v.shape)
        z = signal * (.5 + r) + u / 2
    else:
        p = np.log(x["V"][24] / base)
        if h == 5:
            r = _rank(p - second._market(p))
            z = p + (.5 + q) * u
        else:
            signal = np.median(p, axis=1, keepdims=True)
            r = np.broadcast_to(_rank(signal), v.shape)
            z = p * (.5 + r) + v / 2
    t = (r, q, (r+q)/2, np.minimum(r, q), np.maximum(r, q))[f]
    state = (t > 1/3 + 1e-10).astype(np.intp) + (t > 2/3 + 1e-10)
    return base, z, state


def combine(x, h, j, f, hist):
    """Fit the same three levels as second._fit, including all 51 name weights."""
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
        coef[4:] = level(labels, 1, np.repeat(coef[1:4], 17))
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(2534)
    shape = 36, 17

    def rank(x):
        values = np.round(x, 8)
        out = np.zeros_like(values)
        for i, current in enumerate(values):
            prev = values[max(0, i-22):i]
            tie = (prev == current).sum(axis=0)
            out[i] = ((prev < current).sum(axis=0) + .5 * tie + .5) / (len(prev)+1)
        return out

    def batch():
        v = rng.integers(-2, 3, size=(25, *shape))/8 + rng.normal(0, 1e-10, (25, *shape))
        k = rng.lognormal(size=shape)
        return dict(V=k*np.exp(v), K2=k, J2=k*np.exp(.125))

    past, current = batch(), batch()
    target = rng.lognormal(size=shape)
    target[::3, 5], target[1::3, 5], target[2::3, 5] = 0, np.nan, -1
    worst = 0.
    for h in (1, 5, 22):
        base = past["J2" if h == 22 else "K2"]
        v, d, p = [np.log(past["V"][i]/base) for i in (2, 23, 24)]
        u = v - v.mean(axis=1, keepdims=True)
        s = {1: d.mean(axis=1, keepdims=True), 5: p-p.mean(axis=1, keepdims=True),
             22: np.sort(p, axis=1)[:, 8:9]}[h]
        r, q = np.broadcast_to(rank(s), shape), rank(u)
        np.testing.assert_array_equal(_rank(u[:24]), q[:24])
        np.testing.assert_array_equal(q[0], np.full(17, .5))
        direction = {1: s*(.5+r)+u/2, 5: p+(.5+q)*u, 22: p*(.5+r)+v/2}[h]
        for f, signal in enumerate((r, q, (r+q)/2, np.minimum(r, q), np.maximum(r, q))):
            state = np.searchsorted([1/3+1e-10, 2/3+1e-10], signal, side="left")
            anchor, z, group = design(past, h, 2, f)
            assert anchor is base
            np.testing.assert_array_equal(group, state)
            np.testing.assert_allclose(z, direction, atol=1e-14)
            replay = dict(K2=base, V={2: base*np.exp(direction)},
                          F={4: np.choose(state, [-1., 1., 0.])})
            ref = second._fit([(replay, target)], 5, 2, 3)
            pred, coef = combine(current, h, 2, f, [(past, target)])
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            a, x, labels = design(current, h, 2, f)
            np.testing.assert_array_equal(labels[0], np.ones(17))
            weights = ref[4:].reshape(3, 17)[labels, np.arange(17)]
            np.testing.assert_allclose(pred, a*np.exp(x*weights), rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    print(f"PASS 15 designs, 22-row ranks, ties, prefixes, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
