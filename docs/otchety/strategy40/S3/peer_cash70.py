"""Daily S3 cash ledger for positions already executed at the opening."""

import numpy as np


CELLS_PER_DAY = 9
SCALE = 17.0 / 3.0


def daily(o, c, div, held, fee=0.0005):
    """Return T-011 daily matrices P, G, C, E and M on the input calendar.

    Paired NaNs in O/C denote missing bars. Previous positions and marks
    carry over those bars. The next observed opening realizes the entire
    intervening gap. A missing bar contributes neither a price nor a count
    to the day's mean position. No synthetic exit is added at the end.
    """
    o, c, div, held = (
        np.asarray(values, dtype=float) for values in (o, c, div, held)
    )
    if o.ndim != 2 or any(values.shape != o.shape for values in (c, div, held)):
        raise ValueError("daily expects four equally sized two-dimensional matrices")
    if not np.isscalar(fee) or not np.isfinite(fee) or fee < 0:
        raise ValueError("fee must be a nonnegative finite scalar")
    if not np.all((held == 0) | (held == 1)):
        raise ValueError("held must contain only 0 and 1")

    present = np.isfinite(o) & (o > 0) & np.isfinite(c) & (c > 0)
    missing = np.isnan(o) & np.isnan(c)
    if not np.all(present | missing):
        raise ValueError("O/C must both be finite positive prices or paired NaNs")
    if np.any(~np.isfinite(div[present])) or np.any(div[present] < 0):
        raise ValueError("observed bars must have finite nonnegative dividends")
    if np.any(~(np.isnan(div[missing]) | (div[missing] == 0))):
        raise ValueError("a missing bar cannot carry a dividend")

    times, names = o.shape
    previous_held = np.empty_like(held)
    if times:
        previous_held[0] = 0
        previous_held[1:] = held[:-1]
    if np.any(held[missing] != previous_held[missing]):
        raise ValueError("position changed on a missing bar")

    days = (times + CELLS_PER_DAY - 1) // CELLS_PER_DAY
    result = {key: np.zeros((days, names)) for key in ("P", "G", "C", "E")}
    result["M"] = np.zeros((days, names), dtype=bool)

    for name in range(names):
        rows = np.flatnonzero(present[:, name])
        if not len(rows):
            continue
        indices = rows // CELLS_PER_DAY
        opening = o[rows, name]
        closing = c[rows, name]
        prior = previous_held[rows, name]
        position = held[rows, name]
        gap = np.zeros(len(rows))
        gap[1:] = np.log(opening[1:] / closing[:-1])
        gross = prior * (gap + np.log1p(div[rows, name] / opening))
        gross += position * np.log(closing / opening)
        costs = fee * np.abs(position - prior)
        entries = (prior == 0) & (position == 1)
        count = np.bincount(indices, minlength=days)
        result["M"][:, name] = seen = count > 0
        numerator = np.bincount(indices, weights=position, minlength=days)
        result["P"][seen, name] = SCALE * numerator[seen] / count[seen]
        result["G"][:, name] = SCALE * np.bincount(indices, weights=gross, minlength=days)
        result["C"][:, name] = SCALE * np.bincount(indices, weights=costs, minlength=days)
        result["E"][:, name] = SCALE * np.bincount(indices, weights=entries, minlength=days)

    return result
