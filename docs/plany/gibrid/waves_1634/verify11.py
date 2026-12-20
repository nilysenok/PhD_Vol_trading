"""Independent eleventh wave, retaining personal weights by quarterly agreement."""

import numpy as np

if __package__:
    from . import second, verify10
    from .independent import solve
else:
    import second
    import verify10
    from independent import solve


design = verify10.design


def _retention(training):
    """Accumulate signs only after summing each quarter's observations."""
    positive = np.zeros(51)
    negative = np.zeros(51)
    for labels, ratio, z in training:
        sums = np.zeros(51)
        np.add.at(sums, labels, z * (ratio - 1))
        positive += np.maximum(sums, 0)
        negative += np.maximum(-sums, 0)
    return (1 + np.abs(positive - negative)) / (1 + (positive + negative))


def attenuation(hist, h, j, f):
    """Empty history has no fit. Empty cells within a history retain their prior."""
    if not hist:
        return np.zeros(51)
    return _retention(verify10._quarters(hist, h, j, f))


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    training = list(verify10._quarters(hist, h, j, f))
    coef = np.zeros(55)
    if training:
        labels, ratio, log_change = (np.concatenate(part) for part in zip(*training))
        weights = np.ones_like(ratio)

        def level(group, strength, prior):
            return solve(group, ratio, log_change, weights, -1, 1, np.full(prior.size, strength), prior)

        coef[:1] = level(np.zeros_like(labels), 17, np.zeros(1))
        coef[1:4] = level(labels // 17, 17, np.full(3, coef[0]))
        personal = level(labels, 1, np.repeat(coef[1:4], 17))
        coef[4:] = personal * _retention(training)
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    rng = np.random.default_rng(2284)
    shape = 31, 17
    labels = np.array([0, 0, 1, 2, 3])
    ratio = np.full(5, 2.)
    quarters = [(labels, ratio, np.array([3., -2., 1., -3., -2.])),
                (labels, ratio, np.array([0., -1., 2., 1., -1.]))]
    np.testing.assert_allclose(_retention(quarters)[:5], [1/3, 1., 3/5, 1., 1.])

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
    empty = [(batch(), np.zeros(shape))]
    worst = 0.
    for h in (1, 5, 22):
        for f in range(5):
            np.testing.assert_array_equal(attenuation([], h, 2, f), np.zeros(51))
            np.testing.assert_array_equal(attenuation(empty, h, 2, f), np.ones(51))
            replay, scores = [], []
            for block, y in hist:
                base, z, group = design(block, h, 2, f)
                values = np.where(y > 0, z * (y / base - 1), 0.)
                scores.append(np.concatenate([np.where(group == i, values, 0.).sum(axis=0)
                                              for i in range(3)]))
                encoded = np.choose(group, [-1., 1., 0.])
                replay.append((dict(K2=base, V={2: base*np.exp(z)}, F={4: encoded}), y))
            factor = (1 + np.abs(np.sum(scores, axis=0))) / (1 + np.abs(scores).sum(axis=0))
            observed = attenuation(hist + empty, h, 2, f)
            assert np.all((0 <= observed) & (observed <= 1))
            np.testing.assert_allclose(observed, factor, atol=1e-14, rtol=0)
            ref = second._fit(replay, 5, 2, 3)
            ref[4:] *= factor
            pred, coef = combine(current, h, 2, f, hist)
            np.testing.assert_allclose(coef, ref, rtol=0, atol=1e-12)
            anchor, z, group = design(current, h, 2, f)
            weights = ref[4:].reshape(3, 17)[group, np.arange(17)]
            np.testing.assert_allclose(pred, anchor * np.exp(z * weights), rtol=1e-12)
            worst = max(worst, np.max(np.abs(coef - ref)))
    print(f"PASS 15 designs, 3 quarters, neutral and opposing scores, max weight error {worst:.3g}")


if __name__ == "__main__":
    _check()
