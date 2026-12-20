"""Frozen peer projections at the close of B. The caller applies the morning lag."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HORIZONS = (1, 5, 22)
HISTORY = 22
NAMES = 17


def _fit(gram):
    """Row i predicts i from the other 16 names. Input is A in RMS units."""
    eye = np.eye(NAMES)
    others = 1. - eye
    # Equal coefficients b give ||beta||^2 / 16 = b^2.
    cross = (gram * others).sum(axis=-1)
    power = np.einsum("ij,njk,ik->ni", others, gram, others)
    equal = (cross / (power + 1.))[..., None] * others

    # Schur complement for 17 leave-one-out regressions per A.
    precision = np.linalg.inv(gram + eye / 16.)
    diag = np.diagonal(precision, axis1=-2, axis2=-1)
    free = -(precision / diag[..., None]) * others
    return np.stack((equal, free), axis=1)


def _agreement(gram, weights):
    """Return (1 - T) / 2, using the same weights on A and B."""
    product = np.einsum("npij,njk->npik", weights, gram)
    cross = np.diagonal(product, axis1=-2, axis2=-1)
    projected = (product * weights).sum(axis=-1)
    observed = np.diagonal(gram, axis1=-2, axis2=-1)[:, None]
    total = observed + projected
    return np.divide(cross, total, out=np.full_like(cross, np.nan), where=total > 0)


def _sum_days(values, length):
    return sliding_window_view(values, length, axis=0).sum(axis=-1)


def compute(R):
    """Return z[h, projection, last day of B, stock]. NaN denotes no signal."""
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 3 or R.shape[1:] != (50, NAMES) or np.isinf(R).any():
        raise ValueError("Expected (days, 50, 17) finite returns or NaN")
    days = len(R)
    z = np.full((len(HORIZONS), 2, days, NAMES), np.nan)
    if days <= HISTORY:
        return z

    complete = np.isfinite(R).all(axis=-1)
    values = np.where(complete[..., None], R, 0.)
    grams = np.einsum("dti,dtj->dij", values, values)
    count = complete.sum(axis=-1)
    good = count >= 10

    # Each candidate A has at least one following day. Reuse its fit for all h.
    n = _sum_days(count[:-1], HISTORY)
    base = _sum_days(grams[:-1], HISTORY)
    diagonal = np.diagonal(base, axis1=-2, axis2=-1)
    start = np.flatnonzero((_sum_days(good[:-1], HISTORY) == HISTORY)
                           & (diagonal > 0).all(axis=1))
    if not len(start):
        return z
    scale = np.sqrt(diagonal[start] / n[start, None])
    normalizer = scale[:, :, None] * scale[:, None, :]
    train = base[start] / n[start, None, None] / normalizer
    weights = _fit(train)
    old = _agreement(train, weights)

    for k, h in enumerate(HORIZONS):
        if days < HISTORY + h:
            continue
        ready = _sum_days(good[HISTORY:], h) == h
        fit = np.flatnonzero(start < len(ready))
        idx = fit[ready[start[fit]]]
        if not len(idx):
            continue
        offsets = start[idx]
        block = _sum_days(grams[HISTORY:], h)[offsets] / normalizer[idx]
        new = _agreement(block, weights[idx])
        z[k][:, offsets + HISTORY + h - 1] = (old[idx] - new).transpose(1, 0, 2)
    return z
