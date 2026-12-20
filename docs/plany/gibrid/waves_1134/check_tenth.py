"""Две оценки личного сдвига без второго сигнала, с ограничением и без него."""

import numpy as np


_FIXED = np.isin(np.arange(50) % 25, [13, 14])  # K839 и S839


def _balanced(numer, count):
    """Решаем по логарифму положительной величины min(count) + λ."""
    delta = count - count.min()
    # Среднее арифметическое числителей даёт верхнюю границу корня.
    # В логарифмической координате сумма логарифмов знаменателей выпукла.
    amount = numer.mean(axis=1, keepdims=True)
    for _ in range(32):
        denom = amount + delta
        d = np.log(numer / denom)
        step = d.sum(axis=1, keepdims=True) / (amount / denom).sum(axis=1, keepdims=True)
        if np.max(abs(d.sum(axis=1))) < 1e-14:
            return d
        amount *= np.exp(step)
    raise ArithmeticError("unresolved zero sum of individual offsets")


def _evaluate(a, z, constrained, ratio, observed, count):
    """Значение производной профиля, включая обе разновидности штрафа."""
    weighted = np.exp(-a[:, None, None] * z) * ratio
    numer = 22 + weighted.sum(axis=-1)
    d = np.log(numer / count)
    if constrained.any():
        d[constrained] = _balanced(numer[constrained], count)
    residual = observed - weighted * np.exp(-d[:, :, None])
    derivative = a + np.einsum("mit,mit->m", z, residual) / 17
    return derivative, d


def _fit(z, ratio, observed):
    count = 22 + observed.sum(axis=1)
    constrained = np.arange(50) >= 25
    z = np.ascontiguousarray(np.tile(z, (2, 1, 1)))
    args = ratio, observed, count
    left, dl = _evaluate(np.zeros(50), z, constrained, *args)
    right, dr = _evaluate(np.ones(50), z, constrained, *args)
    result = np.zeros((50, 18))
    result[:, 1:] = dl
    upper = (right <= 0) | _FIXED
    result[upper, 0] = 1
    result[upper, 1:] = dr[upper]
    inside = (left < 0) & ~upper
    if inside.any():
        sub = z[inside]
        flags = constrained[inside]
        lo = np.zeros(len(sub))
        hi = np.ones(len(sub))
        for _ in range(54):
            a = (lo + hi) / 2
            slope, d = _evaluate(a, sub, flags, *args)
            lo = np.where(slope <= 0, a, lo)
            hi = np.where(slope >= 0, a, hi)
        result[inside, 0] = a
        result[inside, 1:] = d
    return result


def combine(K, V, hist):
    coef = np.zeros((50, 18))
    coef[_FIXED, 0] = 1.
    if hist:
        parents, sources, targets = zip(*hist)
        y = np.concatenate(targets).T
        valid = y > 0
        if valid.any():
            base = np.concatenate(parents).T
            ratio = np.divide(y, base, out=np.zeros_like(base, dtype=float), where=valid)
            z = np.log(np.concatenate(sources, axis=1).transpose(0, 2, 1) / base)
            coef = _fit(z, ratio, valid)
    current = np.tile(np.log(V / K), (2, 1, 1))
    shift = coef[:, 0, None, None] * current + coef[:, None, 1:]
    return K * np.exp(shift), coef
