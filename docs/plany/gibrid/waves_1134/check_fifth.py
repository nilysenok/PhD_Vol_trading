"""Независимый расчёт пересмотров 1334–1383 по SPEC5.md."""

import numpy as np

if __package__:
    from .check_next import _minimize, _profile
else:
    from check_next import _minimize, _profile


def _signals(K, live):
    # Номер личной сессии отсчитывается от единицы, нулевой означает пропуск.
    rank = np.cumsum(live, axis=0)
    by_rank = np.full((len(live) + 1, live.shape[1]), -1, dtype=np.int64)
    t, i = np.nonzero(live)
    by_rank[rank[t, i], i] = t - 1
    names = np.arange(live.shape[1])
    indices = {d: by_rank[np.maximum(rank - d + 1, 0), names] for d in (4, 17, 21)}

    levels, deviations = [], []
    for current, past, lag in ((0, 1, 4), (1, 2, 17), (0, 2, 21), (0, 0, 4), (0, None, 4)):
        previous = indices[lag]
        ready = previous >= 0
        if past is None:
            reference = K[:, 1]
        else:
            rows = np.maximum(previous, 0)[None, ...]
            reference = np.take_along_axis(K[:, past], rows, axis=1)
        revision = np.where(ready, np.log(K[:, current] / reference), 0.)
        count = np.maximum(ready.sum(axis=-1, keepdims=True), 1)
        level = ready * (revision.sum(axis=-1, keepdims=True) / count)
        levels.append(level)
        deviations.append(revision - level)
    return np.concatenate(levels), np.concatenate(deviations)


def _signed(z, u, r):
    # Производная после минимизации по b в a=0 указывает нужную полуплоскость.
    zero = np.zeros(len(z))
    derivative = _profile(zero, zero, z, u, r)[1]
    sign = np.where(derivative > 0, -1., 1.)
    result = _minimize(z * sign[:, None], u, r)
    result[:, 0] *= sign
    return result


def combine(K, live, hist):
    samples = [(_signals(old, known), old, y) for old, known, y in hist]
    coef = np.zeros((50, 3, 2))
    for h in range(3):
        data = []
        for (z, u), base, target in samples:
            keep = target[h] > 0
            if keep.any():
                ratio = target[h][keep] / base[:, h][:, keep]
                data.append((z[:, keep], u[:, keep], np.tile(ratio, (5, 1))))
        if data:
            arrays = (np.ascontiguousarray(np.concatenate(parts, axis=1))
                      for parts in zip(*data))
            coef[:, h] = _signed(*arrays)
    z, u = _signals(K, live)
    move = coef[:, :, 0, None, None] * z[:, None] + coef[:, :, 1, None, None] * u[:, None]
    return np.tile(K, (5, 1, 1, 1)) * np.exp(move), coef
