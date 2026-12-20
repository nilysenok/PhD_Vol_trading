"""Независимый расчёт синхронности и прогнозов 1384–1433 по SPEC6.md."""

import numpy as np

if __package__:
    from .check_fifth import _signed
else:
    from check_fifth import _signed


def slots(minutes, close, day, axis, bad):
    """На сетке из 51 закрытия пропуск разрывает оба соседних интервала."""
    grid = np.full((len(axis), 51), np.nan)
    col, remainder = np.divmod(np.asarray(minutes, dtype=np.int64) - 600, 10)
    take = (col >= 0) & (col <= 50) & (remainder == 0) & (day != bad)
    rows = np.searchsorted(axis, day[take])
    inside = rows < len(axis)
    inside[inside] = axis[rows[inside]] == day[take][inside]
    grid[rows[inside], col[take][inside]] = close[take][inside]
    return np.log(grid[:, 1:] / grid[:, :-1])


def _peers(x):
    """Слева и справа от каждого имени, без вычитания его собственного вклада."""
    out = np.zeros_like(x)
    out[..., 1:] = np.cumsum(x[..., :-1], axis=-1)
    out[..., :-1] += np.cumsum(x[..., :0:-1], axis=-1)[..., ::-1]
    return out


def _ratios(x, y, energy, enough, cosine_only=False):
    valid = np.isfinite(x) & enough
    good = valid.sum(axis=1) >= 10
    x = np.where(valid, x, 0.)
    y = np.where(valid, y, 0.)
    xx = (x * x).sum(axis=1)
    yy = (y * y).sum(axis=1)
    xy = x * y
    norm = np.sqrt(xx * yy)

    def ratio(top, bottom):
        return np.divide(top, bottom, where=good & (bottom > 0),
                         out=np.full_like(bottom, np.nan))

    cosine = ratio(xy.sum(axis=1), norm)
    if cosine_only:
        return cosine
    same = np.where(xy > 0, -np.sign(x) * xy, 0.)
    direction = ratio(same.sum(axis=1), norm)
    skew = ratio((-x * np.abs(x)).sum(axis=1), xx)
    agreement = ratio(yy, np.where(valid, energy, 0.).sum(axis=1))
    return cosine, direction, skew, agreement


def daily(R):
    R = np.asarray(R, dtype=np.float64)
    observed = np.isfinite(R)
    count = _peers(observed.astype(np.int64))
    values = np.where(observed, R, 0.)
    mean = _peers(values) / np.maximum(1, count)
    energy = _peers(values * values) / np.maximum(1, count)
    cosine, direction, skew, agreement = _ratios(R, mean, energy, count >= 8)
    shifted = _ratios(np.roll(R, -17, axis=1), mean, energy, count >= 8, True)
    return np.stack((cosine, direction, skew, shifted, agreement))


def _exclusive(x):
    """Суммы до строки методом попарного объединения соседних дат."""
    result = np.zeros_like(x)
    if len(x) > 1:
        pairs = x[:-1:2] + x[1::2]
        prefix = _exclusive(pairs)
        result[1::2] = prefix + x[:-1:2]
        result[2::2] = (prefix + pairs)[:len(result[2::2])]
    return result


def causal(D):
    values = np.asarray(D, dtype=np.float64).swapaxes(0, 1)
    valid = np.isfinite(values)
    count = _exclusive(valid.astype(np.int64))
    total = _exclusive(np.where(valid, values, 0.))
    signal = np.where(valid & (count >= 22), values - total / np.maximum(1, count), np.nan)
    return signal.swapaxes(0, 1)


def _split(C):
    available = np.isfinite(C)
    value = np.where(available, C, 0.)
    n = available.sum(axis=2, keepdims=True)
    z = available * (value.sum(axis=2, keepdims=True) / np.maximum(1, n))
    return z, value - z


def combine(K, C, hist):
    training = [(old, _split(signals), target) for old, signals, target in hist]
    coef = np.zeros((50, 3, 2))
    for h in range(3):
        data = []
        for old, (z, u), y in training:
            keep = y[h] > 0
            if keep.any():
                ratio = y[h][keep] / old[:, h][:, keep]
                data.append((z[:, keep], u[:, keep], ratio))
        if data:
            z, u, r = (np.concatenate(parts, axis=1) for parts in zip(*data))
            coef[:, h] = _signed(np.repeat(z, 10, axis=0), np.repeat(u, 10, axis=0),
                                 np.tile(r, (5, 1)))

    z, u = _split(C)
    a, b = coef.reshape(5, 10, 3, 2).transpose(3, 0, 1, 2)
    move = a[..., None, None] * z[:, None, None] + b[..., None, None] * u[:, None, None]
    return (K * np.exp(move)).reshape(50, *K.shape[1:]), coef
