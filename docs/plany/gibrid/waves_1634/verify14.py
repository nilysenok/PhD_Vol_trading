"""Independent fourteenth wave with quarterly score-based personal penalties."""

import numpy as np

if __package__:
    from . import second, verify13
    from .independent import solve
else:
    import second
    import verify13
    from independent import solve


design = verify13.design


def _penalties(quarters, prior):
    """Accumulate the squared derivative of each quarter at the fitted state."""
    penalty = np.ones(51)
    for label, r, z in quarters:
        slope = np.zeros(51)
        contribution = -z * np.expm1(np.log(r) - prior[label] * z)
        np.add.at(slope, label, contribution)
        penalty += slope**2
    return penalty


def combine(x, h, j, f, hist):
    base, z, state = design(x, h, j, f)
    quarters = list(verify13._quarters(hist, h, j, f))
    coef = np.zeros(55)
    if quarters:
        labels, ratio, change = (np.concatenate(part) for part in zip(*quarters))
        weight = np.ones_like(ratio)

        def level(group, penalty, prior):
            return solve(group, ratio, change, weight, -1, 1, penalty, prior)

        coef[:1] = level(np.zeros_like(labels), np.array([17.]), np.zeros(1))
        coef[1:4] = level(labels // 17, np.full(3, 17.), np.full(3, coef[0]))
        prior = np.repeat(coef[1:4], 17)
        coef[4:] = level(labels, _penalties(quarters, prior), prior)
    return base * np.exp(z * coef[4:][second._labels(state)]), coef


def _check():
    # Opposite scores cancel only if both observations are in the same quarter.
    sample = (np.array([3, 3]), np.array([2., .5]), np.array([1., 2.]))
    separate = [tuple(a[i:i+1] for a in sample) for i in range(2)]
    empty = np.zeros(51)
    np.testing.assert_array_equal(_penalties([sample], empty), np.ones(51))
    assert _penalties(separate, empty)[3] == 3.

    rng = np.random.default_rng(2434)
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
        for f in range(5):
            anchor, z, state = design(current, h, 2, f)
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
    print(f"PASS 15 designs, 3 quarterly penalties, cancellation, max KKT residual {worst:.3g}")


if __name__ == "__main__":
    _check()
