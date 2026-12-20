"""Независимый расчёт 16 дневных признаков из исходных баров."""

import numpy as np


def _divide(x, y):
    out = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=np.float64)
    return np.divide(x, y, out=out, where=y != 0)


def _past(x):
    """Сумма по строго предшествующим датам, без вычитания текущего дня."""
    out = np.zeros_like(x, dtype=np.float64)
    np.cumsum(x[:-1], axis=0, out=out[1:])
    return out


def extract(frame, ticker):
    stamp = frame.timestamp
    if stamp.empty or stamp.hasnans or not stamp.is_monotonic_increasing or stamp.duplicated().any():
        raise ValueError("invalid timestamps")
    prices = frame[["open", "close"]].to_numpy(dtype=np.float64)
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("invalid prices")
    close = prices[:, 1]
    day = stamp.to_numpy(dtype="datetime64[D]")
    dates, first, row = np.unique(day, return_index=True, return_inverse=True)
    start = dates.searchsorted(np.datetime64("2014-06-09"))
    dates = dates[start:]
    output = np.zeros((len(dates), 16))
    if not len(dates):
        return dates, output

    # Переход через границу дня относится к дате правой цены.
    squared = np.zeros_like(close)
    squared[1:] = np.log(close[1:] / close[:-1]) ** 2
    rv = np.add.reduceat(squared, first)[start:]
    output[:, 0] = rv
    output[:, 1] = _divide(squared[first[start:]], rv)

    # На сетке из 51 цены пропуск гасит обе смежные доходности.
    offset = stamp.to_numpy(dtype="datetime64[ns]") - day - np.timedelta64(10, "h")
    step = np.timedelta64(10, "m")
    inside = (offset >= 0 * step) & (offset <= 50 * step)
    if np.any(offset[inside] % step != 0 * step):
        raise ValueError("off-grid timestamp")
    take = inside & (row >= start)
    grid = np.full((len(dates), 51), np.nan)
    grid[row[take] - start, offset[take] // step] = close[take]
    bad = (ticker == "IRAO") & (dates == np.datetime64("2015-01-20"))
    grid[bad] = np.nan
    seen = np.isfinite(grid[:, 1:]) & np.isfinite(grid[:, :-1])
    r = np.zeros(seen.shape)
    r[seen] = np.log(grid[:, 1:][seen] / grid[:, :-1][seen])
    n = seen.sum(1)
    energy = r * r
    total = energy.sum(1)
    output[:, 2] = n / 50
    output[:, 3] = _divide(total, rv)
    output[:, 4] = _divide((energy * (r < 0)).sum(1), total)
    output[:, 5] = _divide(energy.max(1), total)
    output[:, 6] = _divide((energy ** 2).sum(1), total ** 2)
    output[:, 7] = _divide(r.sum(1), np.sqrt(n * total))
    output[:, 8] = _divide((r[:, 1:] * r[:, :-1]).sum(1), total)

    def contrast(b):
        center = _divide((seen * b).sum(1), n)
        return _divide(((b - center[:, None]) * energy).sum(1), total)

    k = np.arange(50)
    u = (k - 24.5) / 25
    shifted = u[(k + 17) % 50]
    for j, b in enumerate((u, u ** 2, shifted, shifted ** 2), 9):
        output[:, j] = contrast(b)

    count = _past(seen)
    accumulated = _past(energy)
    ready = (~seen | ((count >= 5) & (accumulated > 0))).all(1)
    d = _divide(count * seen, accumulated)
    norm = _divide(d.sum(1), n)
    output[:, 13] = np.where(ready, contrast(_divide(d, norm[:, None])), 0)
    output[:, 14] = contrast(k >= 40)
    output[:, 15] = ready & (n >= 10) & (total > 0) & (rv > 0)
    output[bad] = 0
    return dates, output
