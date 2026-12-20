"""Common episodes from a supplied training prefix, using frozen entry bases."""

import numpy as np


def _matrices(hist, end):
    end = np.datetime64(end, "D")
    if len(hist) != 17 or np.isnat(end):
        raise ValueError("expected 17 histories and a training cutoff")
    series = []
    for dates, values in hist:
        d = np.asarray(dates, dtype="datetime64[D]")
        r = np.asarray(values, dtype=float)
        if (d.ndim != 1 or d.shape != r.shape or np.isnat(d).any()
                or (d[1:] <= d[:-1]).any() or (d > end).any()):
            raise ValueError("invalid or untrimmed personal calendar")
        series.append((d, r))
    calendar = np.unique(np.concatenate([d for d, _ in series]))
    calendar = calendar[calendar >= np.datetime64("2014-10-01")]
    base = np.empty((calendar.size, 17))
    facts = np.full_like(base, np.nan)
    for i, (d, r) in enumerate(series):
        pos = d.searchsorted(calendar)
        if (pos < 66).any():
            raise ValueError("fewer than 66 earlier personal positions")
        past = r[pos[:, None] - np.arange(66, 0, -1)]
        positive = np.isfinite(past) & (past > 0)
        counts = positive.sum(axis=1)
        if (counts == 0).any():
            raise ValueError("empty positive baseline")
        base[:, i] = np.where(positive, past, 0.).sum(axis=1) / counts
        rows = np.flatnonzero(pos < d.size)
        rows = rows[d[pos[rows]] == calendar[rows]]
        obs = r[pos[rows]]
        facts[rows, i] = np.where(np.isfinite(obs) & (obs > 0), obs, np.nan)
    return base, facts


def verify(hist, end):
    """Count observed transitions only inside uninterrupted runs of usable days."""
    base, facts = _matrices(hist, end)
    usable = np.isfinite(facts).sum(axis=1) >= 9
    bounds = np.flatnonzero(np.diff(np.r_[False, usable, False])).reshape(-1, 2)
    counts = dict(days=len(usable), gaps=int((~usable).sum()), starts=0,
                  right=0, low_low=0, low_high=0, max_age=0)
    bins = (1, 2, 5, 22)
    for k in bins:
        counts[f"keep{k}"] = counts[f"exit{k}"] = 0

    for left, right in bounds.tolist():
        ratios = facts[left:right] / base[left:right]
        candidates = np.flatnonzero(np.nanmedian(ratios, axis=1) > 2 + 1e-10)
        low = left
        for offset in candidates.tolist():
            start = left + offset
            if start < low:
                continue
            counts["starts"] += 1
            counts["low_high"] += int(start > left)
            counts["low_low"] += max(0, start - low - 1)
            # The first day at or below the frozen threshold is itself low.
            future = facts[start + 1:right] / base[start]
            exits = np.flatnonzero(np.nanmedian(future, axis=1) <= 1 + 1e-10)
            low = start + 1 + int(exits[0]) if exits.size else right
            duration = low - start
            counts["max_age"] = max(counts["max_age"], duration)
            for k, upper in zip(bins, (2, 5, 22, duration + 1)):
                counts[f"keep{k}"] += max(0, min(duration, upper) - k)
                counts[f"exit{k}"] += int(low < right and k <= duration < upper)
            if low == right:
                counts["right"] = int(right == len(usable))
                break
        counts["low_low"] += max(0, right - low - 1)

    pairs = sum(n for key, n in counts.items() if key.startswith(("low_", "keep", "exit")))
    assert pairs == counts["days"] - counts["gaps"] - len(bounds)
    return counts


def _synthetic():
    def run(values):
        x = np.broadcast_to(np.asarray(values, float)[:, None], (len(values), 17)).copy()
        return check(x)

    def check(x):
        d = np.concatenate((np.datetime64("2014-10-01") + np.arange(-66, 0),
                            np.datetime64("2014-12-31") + np.arange(len(x))))
        h = [(d, np.r_[np.ones(66), x[:, i]] * (i + 1)) for i in range(17)]
        return verify(h, d[-1])

    c = run([100., 1.5, 1., 1., 10., 2.])
    assert (c["starts"], c["low_high"], c["low_low"], c["keep1"],
            c["exit2"], c["exit1"], c["right"]) == (2, 1, 1, 1, 1, 1, 0)
    for n in (1, 2, 4, 5, 21, 22, 24):
        c = run([3.] * n + [1.])
        assert c["max_age"] == n and c["low_high"] == 0
        assert c[f"exit{max(k for k in (1, 2, 5, 22) if k <= n)}"] == 1
        assert sum(c[f"keep{k}"] for k in (1, 2, 5, 22)) == n - 1
    c = run([3.] * 24)
    assert c["right"] == 1 and c["keep22"] == 2 and c["keep5"] == 17
    x = np.full((3, 17), 3.)
    x[1, 8:] = 0
    x[2, 9:] = 0
    c = check(x)
    assert (c["gaps"], c["starts"], c["right"], c["max_age"]) == (1, 2, 1, 1)
    assert run([2.])["starts"] == 0
    assert run([0., 0.])["gaps"] == 2
    assert run([1.] * 10)["low_low"] == 9
    print("PASS frozen bases, censoring, observed pairs and age bands")


if __name__ == "__main__":
    _synthetic()
