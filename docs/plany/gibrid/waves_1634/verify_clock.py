"""Clock contrasts from within-day returns. Output is dated before the release lag."""

import numpy as np


_LEFT, _RIGHT = np.triu_indices(17, 1)
_KEEP = ~np.eye(17, dtype=bool)
# Every distinct unordered pair counts twice, unless it contains the recipient.
_PAIR = 2. * (_KEEP[_LEFT] & _KEEP[_RIGHT])


def _moments(r, valid):
    n = valid.sum(axis=-1, keepdims=True) - valid
    y = np.where(valid, r, 0.)
    squares = np.einsum("...i,ij->...j", y * y, _KEEP)
    products = np.empty_like(squares)
    for start in range(0, len(r), 96):
        x = y[start:start+96].reshape(-1, 17)
        pairs = x[:, _LEFT] * x[:, _RIGHT]
        total = np.einsum("ip,pj->ij", pairs, _PAIR)
        products[start:start+96] = total.reshape(-1, 50, 17)
    e = np.full_like(squares, np.nan)
    c = np.full_like(squares, np.nan)
    np.divide(squares, n, out=e, where=n >= 8)
    np.divide(products, n * (n - 1), out=c, where=n >= 8)
    return e, c


def _history(x):
    """Mean of the previous 22 valid observations, only at valid positions."""
    data = x.reshape(len(x), -1)
    out = np.full_like(data, np.nan)
    kernel = np.full(22, 1 / 22)
    for i, series in enumerate(data.T):
        dates = np.flatnonzero(np.isfinite(series))
        if dates.size > 22:
            out[dates[22:], i] = np.correlate(series[dates[:-1]], kernel, "valid")
    return out.reshape(x.shape)


def _contrast(e, c, normalizer, raw=False):
    eligible = np.isfinite(e) & (normalizer > 0)
    pairs = eligible[:, :25] & eligible[:, 25:]
    use = np.concatenate((pairs, pairs), axis=1)
    weight = np.zeros_like(e)
    if raw:
        weight[use] = 1.
    else:
        np.divide(1., normalizer, out=weight, where=use)

    def sums(values):
        terms = np.where(use, values * weight, 0.)
        return terms.reshape(len(e), 2, 25, 17).sum(axis=2)

    numerator, denominator = sums(c), sums(e)
    side = np.full_like(numerator, np.nan)
    np.divide(numerator, denominator, out=side, where=denominator > 0)
    return np.where(pairs.sum(axis=1) >= 10, (side[:, 1] - side[:, 0]) / 2, np.nan)


def compute(R):
    """Return three centered series of shape (3, D, 17), with unavailable values zero."""
    r = np.asarray(R, dtype=float)
    if r.ndim != 3 or r.shape[1:] != (50, 17):
        raise ValueError("expected returns of shape (D, 50, 17)")
    if not len(r):
        return np.zeros((3, 0, 17))
    valid = np.isfinite(r)
    e, c = _moments(r, valid)
    normalizer = _history(e)
    first = _contrast(e, c, normalizer)
    second = _contrast(e, c, normalizer, raw=True)
    common = valid[:, :25] & valid[:, 25:]
    e, c = _moments(r, np.concatenate((common, common), axis=1))
    third = _contrast(e, c, normalizer)
    values = np.stack((first, second, third), axis=1)
    centered = values - _history(values)
    return np.where(np.isfinite(centered), centered, 0.).transpose(1, 0, 2)


def _check():
    rng = np.random.default_rng(1634)
    r = rng.normal(size=(90, 50, 17))
    full = compute(r)
    assert not full[:, :44].any() and np.all(full[:, 44] != 0)
    np.testing.assert_array_equal(full[0], full[2])
    assert not compute(np.zeros_like(r)).any()
    r[20] = np.nan
    r[38] = 0.
    r[65, :16] = np.nan
    r[70, :25, :5] = np.nan
    r[70, 25:, 5:10] = np.nan
    r[71:, 1:15, 1:6] = np.nan
    result = compute(r)
    assert not result[:, :46].any() and np.all(result[:, 46] != 0)
    assert not result[:, 65].any()
    assert not result[2, 70].any() and np.all(result[:2, 70] != 0)
    np.testing.assert_array_equal(compute(r[:72]), result[:, :72])
    changed = r.copy()
    changed[72:] *= -rng.uniform(size=changed[72:].shape)
    np.testing.assert_array_equal(compute(changed)[:, :72], result[:, :72])
    np.testing.assert_allclose(compute(r * 317), result, atol=1e-14)
    np.testing.assert_allclose(compute(np.roll(r, 25, axis=1)), -result, atol=1e-14)
    changed = r.copy()
    changed[:, :, 8] = np.nan
    np.testing.assert_array_equal(compute(changed)[:, :, 8], result[:, :, 8])
    e, c = _moments(r, np.isfinite(r))
    for i in range(17):
        x = np.delete(r, i, axis=2)
        n = np.isfinite(x).sum(axis=2)
        sq = np.nansum(x**2, axis=2)
        keep = n >= 8
        ref = (np.nansum(x, axis=2)**2 - sq)[keep] / (n[keep] * (n[keep] - 1))
        np.testing.assert_allclose(c[:, :, i][keep], ref, atol=1e-14)
        np.testing.assert_allclose(e[:, :, i][keep], sq[keep] / n[keep], atol=1e-14)
        np.testing.assert_array_equal(np.isfinite(e[:, :, i]), keep)
    print("PASS pair identity, histories, support, zero activity, units, halves, prefix and recipient")


if __name__ == "__main__":
    _check()
