"""Независимый расчёт 1284–1333 с последовательным обновлением по утрам."""

import numpy as np


def combine(K, origin, seen):
    """Состояние калибровки существует только в пределах одного блока."""
    K = np.asarray(K, dtype=np.float64)
    models, terms, days, names = K.shape
    numer = np.full((5, models, terms, names), 5.0)
    denom = np.full((5, 1, terms, names), 5.0)
    result = np.empty((5, *K.shape))
    peers = 1 - np.eye(names)
    ratios = np.zeros_like(numer[0])

    for t in range(days):
        issued = origin[:, t]
        arrived = issued >= 0
        h, i = np.nonzero(arrived)
        if len(h):
            ratios.fill(0)
            ratios[:, h, i] = seen[h, t, i] / K[:, h, issued[h, i], i]

            # 1284. Одно наблюдение за утро, независимо от числа имён.
            count = arrived.sum(axis=1, keepdims=True)
            average = ratios.sum(axis=2, keepdims=True) / np.maximum(count, 1)
            numer[0] += average
            denom[0] += count > 0

            # 1294. Сначала каждый эмитент получает один голос по всем срокам.
            horizons = arrived.sum(axis=0)
            pooled = ratios.sum(axis=1) / np.maximum(horizons, 1)
            daily = pooled.sum(axis=1) / np.count_nonzero(horizons)
            numer[1] += daily[:, None, None]
            denom[1] += 1

            # 1304. Только личное наблюдение по собственному сроку.
            numer[2] += ratios
            denom[2] += arrived

            # 1314. Суммируем сразу по остальным, без вычитания больших чисел.
            others = count - arrived
            peer_sum = np.einsum("khi,ji->khj", ratios, peers)
            numer[3] += peer_sum / np.maximum(others, 1)
            denom[3] += others > 0

            # 1324. Утро с одной бумагой не обновляет относительную ошибку.
            enough = count >= 2
            numer[4] += np.divide(ratios, average, where=enough, out=np.zeros_like(ratios))
            denom[4] += arrived & enough

        scale = numer / denom
        scale[4] *= (1 / scale[4]).mean(axis=-1, keepdims=True)
        result[:, :, :, t] = K[:, :, t] * np.clip(scale, .5, 2.)

    return result.reshape(5 * models, terms, days, names)
