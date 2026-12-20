"""Intraday market paths ending at the close of each day, before the morning lag."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _others(values):
    # Exclude the receiver even from rounding errors in the sum.
    left = np.cumsum(values[..., :-1], axis=-1)
    right = np.cumsum(values[..., :0:-1], axis=-1)
    out = np.zeros(values.shape, dtype=left.dtype)
    out[..., 1:] = left
    out[..., :-1] += right[..., ::-1]
    return out


def _depths(steps):
    levels = steps.cumsum(axis=-1)
    # Include the initial level S_0 = 0 in both extrema.
    end = levels[..., -1]
    down = np.maximum(0., levels.max(axis=-1)) - end
    reverse = -np.minimum(0., levels.min(axis=-1))
    return down, reverse, end


def compute(R):
    """Return (Z, Z with first 17 days reversed, D, D_rev, return), all tanh-scaled."""
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 3 or R.shape[1:] != (50, 17) or np.isinf(R).any():
        raise ValueError("Expected (days, 50, 17) finite returns or NaN")
    result = np.zeros((5, len(R), 17))
    if len(R) < 22:
        return result

    seen = np.isfinite(R)
    count = _others(seen)
    totals = _others(np.where(seen, R, 0.))
    slots = count >= 8
    means = np.divide(totals, count, out=np.zeros_like(totals), where=slots)
    daily = means.sum(axis=1)
    valid = slots.sum(axis=1) >= 10

    steps = sliding_window_view(daily, 22, axis=0)
    ready = sliding_window_view(valid, 22, axis=0).all(axis=-1)
    energy = np.sqrt(np.sum(steps ** 2, axis=-1))
    ready &= energy > 0
    down, reverse, end = _depths(steps)
    permuted = np.concatenate((steps[..., 16::-1], steps[..., 17:]), axis=-1)
    alt, alt_reverse, _ = _depths(permuted)
    raw = np.stack((down - reverse, alt - alt_reverse, down, reverse, end))
    target = result[:, 21:]
    np.divide(raw, energy, out=target, where=ready)
    np.tanh(target, out=target)
    return result
