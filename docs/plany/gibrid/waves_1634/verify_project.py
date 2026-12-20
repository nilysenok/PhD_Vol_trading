"""Common-slot residual paths, independent augmented least-squares calculation."""
import numpy as np


HORIZONS = (1, 5, 22)
OTHER = np.ones((17, 17)) - np.eye(17)
DONORS = tuple(np.flatnonzero(col) for col in OTHER.T)


def _coefficients(a):
    """Columns are recipients. Every diagonal is zero, including the equal-weight fit."""
    total = np.einsum('ti,ij->tj', a, OTHER)
    common = np.sum(a * total, axis=0) / (np.sum(total**2, axis=0) + len(a))
    equal = OTHER * common
    # a = QR with orthonormal columns of Q. Dropping Q preserves every residual
    # norm, including after any column is removed and used as a response.
    r = np.linalg.qr(a, mode='r')
    design = np.empty((33, 16))
    design[17:] = np.eye(16) * (np.sqrt(len(a))/4)
    response = np.zeros(33)
    free = np.zeros_like(OTHER)
    for i, donors in enumerate(DONORS):
        design[:17] = r[:, donors]
        response[:17] = r[:, i]
        beta, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
        if rank != 16:
            raise ArithmeticError('rank deficiency despite full ridge block')
        free[donors, i] = beta
    return np.hstack((equal, free))


def _ratio(x, coef):
    fitted = np.einsum('ti,ij->tj', x, coef)
    own = np.tile(x, (1, 2))
    denom = np.sum(own**2 + fitted**2, axis=0)
    error = np.sum((own-fitted)**2, axis=0)
    return np.divide(error, denom, out=np.full(34, np.nan), where=denom > 0).reshape(2, 17)


def compute(R):
    """Return (horizon, projection, last day of B, recipient), without an issue lag."""
    values = np.asarray(R, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (50, 17):
        raise ValueError('expected (days, 50, 17)')
    result = np.full((3, 2, len(values), 17), np.nan)
    complete = np.isfinite(values).all(axis=2)
    counts = complete.sum(axis=1)
    ends = np.r_[0, np.cumsum(counts)]
    missing = np.r_[0, np.cumsum(counts < 10)]
    rows = values[complete]
    # The same A and projection apply to all B windows starting on the same day.
    for start in range(22, len(values)):
        left = start-22
        if missing[start+1] != missing[left]:
            continue
        a = rows[ends[left]:ends[start]]
        rms = np.sqrt(np.mean(a**2, axis=0))
        if not (rms > 0).all():
            continue
        normalized = a/rms
        coef = _coefficients(normalized)
        initial = _ratio(normalized, coef)
        for k, h in enumerate(HORIZONS):
            stop = start+h
            if stop > len(values) or missing[stop] != missing[start]:
                break
            b = rows[ends[start]:ends[stop]]/rms
            result[k, :, stop-1] = (_ratio(b, coef)-initial)/2
    return result


def _check():
    """Compare with direct normal equations on synthetic, uncompressed design matrices."""
    rng = np.random.default_rng(1884)
    r = rng.normal(size=(64, 50, 17))
    r[:, 10:, 5] = np.nan
    r[1::2, 10:17, 5] = rng.normal(size=(32, 7))
    r[:22, :, 3] = 2*r[:22, :, 4]
    r[22, :10, 7] = 0.
    z = compute(r)
    assert z.shape == (3, 2, 64, 17) and np.nanmax(abs(z)) <= 1
    worst = 0.
    for k, h in enumerate(HORIZONS):
        assert np.isnan(z[k, :, :21+h]).all()
        assert np.isfinite(z[k, :, 21+h:]).all()
        for first in (22, 38):
            def window(start, stop):
                data = r[start:stop].reshape(-1, 17)
                return data[~np.isnan(data).any(axis=1)]
            a, b = window(first-22, first), window(first, first+h)
            scale = np.linalg.norm(a, axis=0) / np.sqrt(len(a))
            a, b = a/scale, b/scale
            for i in range(17):
                x = a[:, i]
                X = np.delete(a, i, axis=1)
                gram = np.dot(X.T, X)/len(a) + np.eye(16)/16
                rhs = np.dot(X.T, x)/len(a)
                for j, beta in enumerate((np.full(16, rhs.sum()/gram.sum()), np.linalg.solve(gram, rhs))):
                    def ratio(data):
                        y = data[:, i]
                        yhat = np.dot(np.delete(data, i, axis=1), beta)
                        return 1-2*np.dot(y, yhat)/(np.dot(y, y) + np.dot(yhat, yhat))
                    expected = (ratio(b)-ratio(a))/2
                    worst = max(worst, abs(expected-z[k, j, first+h-1, i]))
    assert worst < 1e-11
    # A missing complete slot on a 10-slot day leaves only nine. No calendar compression.
    damaged = r.copy()
    damaged[18, 0, 3] = np.nan
    bad = compute(damaged)
    for k, h in enumerate(HORIZONS):
        assert np.isnan(bad[k, :, :18+22+h]).all()
        np.testing.assert_array_equal(bad[k, :, 18+22+h:], z[k, :, 18+22+h:])
    np.testing.assert_array_equal(compute(r[:46]), z[:, :, :46])
    changed = r.copy()
    changed[46:] *= -10
    np.testing.assert_array_equal(compute(changed)[:, :, :46], z[:, :, :46])
    np.testing.assert_allclose(compute(r*np.arange(1, 18)), z, atol=1e-12, rtol=0)
    empty = r[:23].copy()
    empty[:22, :, 2] = 0.
    assert np.isnan(compute(empty)).all()
    empty = r[:23].copy()
    empty[-1] = 0.
    assert np.isnan(compute(empty)).all()
    # Exchange two donors in B only. Equal training RMS keeps their standardized sum fixed.
    swapped = r[:23].copy()
    swapped[:22, :, 1] = -swapped[:22, :, 4]
    unpermuted = compute(swapped)
    swapped[22, :, [1, 4]] = swapped[22, :, [4, 1]]
    altered = compute(swapped)
    assert abs(unpermuted[0, 0, 22, 3]-altered[0, 0, 22, 3]) < 1e-12
    assert abs(unpermuted[0, 1, 22, 3]-altered[0, 1, 22, 3]) > 1e-6
    print(f'PASS three horizons, two projections, masks, donor swap, prefix, max error {worst:.3g}')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Requires assertions')
    _check()
