"""Independent 22-day path factors. Values include the last day, with no issue lag."""
import numpy as np


def compute(R):
    values = np.asarray(R, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (50, 17) or np.isinf(values).any():
        raise ValueError('Expected finite returns or NaN on a days x 50 x 17 grid')
    days = len(values)
    result = np.zeros((5, days, 17))
    if days < 22:
        return result

    for recipient in range(17):
        # Exclude first, even if the recipient is missing or dominates the market.
        peers = np.concatenate((values[:, :, :recipient], values[:, :, recipient+1:]), axis=2)
        count = np.isfinite(peers).sum(axis=2)
        valid = count >= 8
        means = np.divide(np.nansum(peers, axis=2), count, out=np.zeros_like(count, float), where=valid)
        daily = means.sum(axis=1)
        daily[valid.sum(axis=1) < 10] = np.nan
        windows = np.lib.stride_tricks.sliding_window_view(daily, 22)
        scale = np.max(np.abs(windows), axis=1)
        ok = np.isfinite(scale) & (scale > 0)
        if not ok.any():
            continue

        # Normalize before squaring, preserving all ratios even for tiny daily moves.
        steps = windows[ok] / scale[ok, None]
        norm = np.linalg.norm(steps, axis=1)
        path = np.cumsum(steps, axis=1)
        low = path.min(axis=1, initial=0.)
        high = path.max(axis=1, initial=0.)
        end = path[:, -1]
        # Reversed prefix visits levels S17 - S_k for k=17,...,0.
        # Subsequent path levels, including S22, are unchanged.
        pivot = path[:, 16]
        prefix = path[:, :17]
        tail = path[:, 17:]
        high_alt = np.maximum(pivot - prefix.min(axis=1, initial=0.), tail.max(axis=1))
        low_alt = np.minimum(pivot - prefix.max(axis=1, initial=0.), tail.min(axis=1))
        scores = np.stack((high + low - end, high_alt + low_alt - end,
                           high - end, -low, end))
        result[:, np.flatnonzero(ok) + 21, recipient] = np.tanh(scores / norm)
    return result


def synthetic():
    # Exactly 10 slots, 8 peers. The first 8 recipients have only 7 eligible peers.
    r = np.full((45, 50, 17), np.nan)
    r[:, :10, :8] = 0.
    r[[0, 1, 2, 17, 18], 0, :8] = np.array([4., -5., 2., -3., 3.])[:, None]
    a = compute(r)
    assert a.shape == (5, 45, 17)
    np.testing.assert_array_equal(a[:, :21], 0.)
    np.testing.assert_array_equal(a[:, :, :8], 0.)
    np.testing.assert_array_equal(a[:, 40:], 0.)
    expected = np.tanh(np.array([1., -2., 3., 2., 1.]) / np.sqrt(63))
    np.testing.assert_allclose(a[:, 21, 8:], np.tile(expected[:, None], (1, 9)), atol=1e-14)
    np.testing.assert_allclose(compute(r * 1e-175), a, atol=1e-14)

    # A missing slot invalidates all windows covering day 22, without compressing time.
    r[:, 0, :8] = 1.
    r[22, 9, :8] = np.nan
    b = compute(r)
    np.testing.assert_array_equal(b[:, 22:44], 0.)
    np.testing.assert_array_equal(b[:4], 0.)
    np.testing.assert_allclose(b[4, [21, 44], 16], np.tanh(np.sqrt(22)))
    np.testing.assert_array_equal(compute(r[:21]), 0.)

    # Directly reverse the first 17 dates of each window and compare with the identity.
    rng = np.random.default_rng(842)
    raw = rng.normal(size=(51, 50, 17))
    raw[rng.random(raw.shape) < .35] = np.nan
    actual = compute(raw)
    for end in (22, 39, 51):
        rev = raw[end-22:end].copy()
        rev[:17] = rev[:17][::-1].copy()
        np.testing.assert_allclose(compute(rev)[0, -1], actual[1, end-1], atol=1e-14)
    changed = raw.copy()
    changed[:, :, 8] = 1e100
    np.testing.assert_array_equal(compute(changed)[:, :, 8], actual[:, :, 8])
    changed = raw.copy()
    changed[29:] = np.nan
    np.testing.assert_array_equal(compute(changed)[:, :29], actual[:, :29])
    np.testing.assert_array_equal(compute(raw[:29]), actual[:, :29])
    print('PASS synthetic paths, thresholds, missing days, reversal, peer exclusion, prefix')


if __name__ == '__main__':
    synthetic()
