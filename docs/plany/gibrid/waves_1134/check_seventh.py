"""Независимый расчёт 1434–1483 методом бисекции по SPEC7.md."""

import numpy as np


def _bisect(z, ratio):
    """Одновременно решаем 75 скалярных задач на единичном отрезке."""
    def derivative(w, columns):
        residual = np.exp(-w[:, None] * columns)
        residual *= ratio
        residual -= 1
        return w - np.einsum("ij,ij->i", columns, residual) / 17

    weight = np.zeros(len(z))
    left = derivative(weight, z) >= 0
    right = derivative(np.ones_like(weight), z) <= 0
    weight[right] = 1.
    interior = ~(left | right)
    if interior.any():
        subset = z[interior]
        lo = np.zeros(len(subset))
        hi = np.ones(len(subset))
        for _ in range(54):
            mid = (lo + hi) / 2
            slope = derivative(mid, subset)
            lo[slope <= 0] = mid[slope <= 0]
            hi[slope >= 0] = mid[slope >= 0]
        weight[interior] = (lo + hi) / 2
    return weight


def combine(K, V, hist):
    signals, ratios = [], []
    for base, controls, y in hist:
        keep = y > 0
        if keep.any():
            signals.append(np.log(controls[:, keep] / base[keep]))
            ratios.append(y[keep] / base[keep])
    coef = np.zeros((50, 2))
    if signals:
        z = np.ascontiguousarray(np.concatenate(signals, axis=1))
        columns = np.concatenate((z, np.maximum(z, 0), np.minimum(z, 0)))
        weight = _bisect(columns, np.concatenate(ratios))
        coef[:, 0] = weight[:50]
        coef[25:, 1] = weight[50:]

    current = np.log(V / K)
    common = coef[:25, 0, None, None] * current
    separate = np.where(current > 0, coef[25:, 0, None, None], coef[25:, 1, None, None])
    correction = np.concatenate((common, current * separate))
    return K * np.exp(correction), coef
