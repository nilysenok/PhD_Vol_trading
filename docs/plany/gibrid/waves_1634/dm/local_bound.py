"""Exact Bartlett decomposition and necessary local conditions for the existing DM test."""

import numpy as np
from scipy.stats import norm

Z = norm.isf(0.005)


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-15, rtol=2e-10, equal_nan=False)


def windows(d, b):
    """Include partial windows at either edge. A pair k positions apart appears b-k times."""
    t = len(d)
    if not (1 <= b < t and np.isfinite(d).all()):
        raise ValueError("Invalid bandwidth or input")
    stop = np.arange(1, t + b)
    start, stop = np.maximum(0, stop - b), np.minimum(t, stop)
    raw = np.convolve(d, np.ones(b))
    centered = raw - (stop - start) * d.mean()
    close(centered, np.convolve(d - d.mean(), np.ones(b)))
    return start, stop, raw, centered


def condition(raw, fraction, remaining, b):
    """Positive boundary of x² > Z² B(x). Each fixed sum is raw - fraction*x."""
    if remaining <= 0 or len(raw) == 0:
        raise ValueError("Need both fixed and free windows")

    def inner(v, w):
        return ((v * w).sum() + v.sum() * w.sum() / remaining) / b

    def floor(x):
        y = raw - fraction * x
        return inner(y, y)

    a = 1 - Z ** 2 * inner(fraction, fraction)
    c = Z ** 2 * inner(raw, raw)
    linear = Z ** 2 * inner(raw, fraction)
    if not (a > 0 and c > 0):
        raise ValueError("This diagnostic requires a unique positive root")
    root = (np.sqrt(linear ** 2 + a * c) - linear) / a
    close(root ** 2, Z ** 2 * floor(root))
    return root, floor


def limits(d, dates, b, variance, full):
    """Separate restrictions on the largest daily delta's neighbourhood and calendar 2022."""
    start, stop, raw, centered = windows(d, b)
    close((centered ** 2).sum() / b, variance)
    k = np.argmax(abs(d))
    masks = {"peak": (start <= k) & (k < stop)}
    years = dates.year.to_numpy()
    if full:
        masks["year2022"] = (years[start] == 2022) & (years[stop - 1] == 2022)
    for name, mask in masks.items():
        first, end = start[mask].min(), stop[mask].max()
        count = np.count_nonzero(mask)
        if name == "peak" and count != b:
            raise ValueError("Lost a window around the peak")
        frac = (stop[mask] - start[mask]) / len(d)
        root, floor = condition(raw[mask], frac, len(mask) - count, b)
        actual = d.sum()
        v_fixed = (centered[mask] ** 2).sum() / b
        lower = floor(actual)
        if not (actual > 0 and v_fixed <= lower + 1e-15 and lower <= variance + 1e-15):
            raise ValueError("Inconsistent variance bound")
        if (actual > root) != (actual ** 2 > Z ** 2 * lower):
            raise ValueError("Boundary sign")
        yield dict(restriction=name, first=dates[first].date(), last=dates[end-1].date(),
                   n_dates=end-first, n_windows=count, fixed_sum=d[first:end].sum(), total=actual,
                   window_share=v_fixed / variance, floor_V=lower,
                   dm_cap_at_S=actual / np.sqrt(lower), necessary_S_gt=root,
                   root_over_S=root / actual, blocked_at_S=int(actual <= root))


def calendar(d, dates, b, variance):
    """Allocate windows to years only when all their observed dates belong to that year."""
    start, stop, _, centered = windows(d, b)
    years = dates.year.to_numpy()
    inside = years[start] == years[stop - 1]
    energy = centered ** 2 / b
    rows = []
    for year in np.unique(years):
        v = d[years == year]
        mask = inside & (years[start] == year)
        rows.append(dict(year=str(year), n=len(v), gains=v[v > 0].sum(), losses=v[v < 0].sum(),
                         net=v.sum(), pos_fraction=(v > 0).mean(), median=np.median(v),
                         n_windows=mask.sum(), V_share=energy[mask].sum() / variance))
    rows.append(dict(year="cross", n_windows=(~inside).sum(),
                     V_share=energy[~inside].sum() / variance))
    close(sum(row["V_share"] for row in rows), 1)
    close(sum(row["net"] for row in rows[:-1]), d.sum())
    return rows


def synthetic():
    """Direct Bartlett pair matrix including endpoints. Verify special cases and lower bound."""
    n = 67
    rng = np.random.default_rng(1634)
    for b in (1, 8, 9, 22):
        dist = abs(np.subtract.outer(np.arange(n), np.arange(n)))
        kernel = np.maximum(1 - dist / b, 0)
        for k in (0, n // 2, n - 1):
            pulse = np.eye(n)[k]
            z = pulse - pulse.mean()
            start, stop, raw, w = windows(pulse, b)
            v = (w ** 2).sum() / b
            close(v, (kernel * np.outer(z, z)).sum())
            if k == n // 2:
                close(v, 1 - b / n - (b ** 2 - 1) / (3 * n ** 2))
            fixed = (start <= k) & (k < stop)
            frac = (stop[fixed] - start[fixed]) / n
            root, floor = condition(raw[fixed], frac, len(w) - b, b)
            diff = rng.normal(size=n)
            diff[max(k-b+1, 0):k+b] = 0
            alt = pulse + diff
            _, _, changed, wc = windows(alt, b)
            close(changed[fixed], raw[fixed])
            if floor(alt.sum()) > (wc ** 2).sum() / b + 1e-14 or root <= 1:
                raise ValueError("Synthetic fixed-window check")
