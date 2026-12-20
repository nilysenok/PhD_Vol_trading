"""Независимое оценивание направлений и смесей по ESTIMATE.md."""

import numpy as np

if __package__:
    from .verify import predict
else:
    from verify import predict


def _directions(theta):
    V = np.zeros((7, 222))
    V[0, 34] = .25
    V[1, 35:52] = .20
    V[2, 17:34] = .25 * theta[17:34]
    V[3, 52:69] = .30
    # Конец каждой очередной строки развёрнутого нижнего треугольника.
    diag = 68 + np.cumsum(np.arange(1, 18))
    V[4, diag] = .15
    V[5, 69:] = .25 * theta[69:]
    V[5, diag] = 0
    V[6, :17] = .10
    return V


def fit(theta, loc, pi, rv, start, dates, target):
    theta = np.asarray(theta, dtype=np.float64)
    mature = target > 0
    n = mature.sum(0)
    if np.any(n == 0):
        raise ValueError("missing target for an entire name and horizon")
    directions = _directions(theta)
    args = loc, pi, rv, start, dates
    F = predict(theta[None], *args)[0]
    shifted = predict(theta + 1e-20j * directions, *args)
    design = np.moveaxis(np.log(shifted).imag / 1e-20, 0, -1)

    # Внутри срока каждая бумага получает 1/17 независимо от числа дат.
    matrix = np.zeros((3, 7, 7))
    rhs = np.zeros((3, 7))
    for h in range(3):
        keep = mature[..., h]
        z = design[:, :, h][keep]
        r = target[..., h][keep] / F[..., h][keep]
        w = (keep / (17 * n[:, h]))[keep]
        matrix[h] = np.einsum("ni,nj->ij", z * (w * r)[:, None], z)
        rhs[h] = np.einsum("ni,n->i", z, w * (r - 1))

    pooled = matrix.mean(0), rhs.mean(0)
    coeff = np.zeros((10, 7))
    selections = [[0], [1], [2], [3], [4, 5], list(range(6))] + [list(range(7))] * 4
    for i, ids in enumerate(selections):
        A, b = pooled if i < 7 else (matrix[i - 7], rhs[i - 7])
        step = np.linalg.solve(A[np.ix_(ids, ids)] + .001 * np.eye(len(ids)), b[ids])
        coeff[i, ids] = step / max(1, np.linalg.norm(step))
    return theta + np.einsum("ij,jk->ik", coeff, directions), coeff


def _signals(U, F):
    raw = np.log(U / F)
    profile = raw + np.log((F / U).mean(axis=-1, keepdims=True))
    return np.concatenate((raw, profile), axis=0)


def _optimal(hist):
    past, ratios = [], []
    for U, _, F, _, y in hist:
        observed = y > 0
        if observed.any():
            past.append(_signals(U, F)[:, observed])
            ratios.append(y[observed] / F[observed])
    if not past:
        return np.zeros(20)
    z = np.concatenate(past, axis=1)
    r = np.concatenate(ratios)

    # Строго возрастающая производная. Граничные решения оставляем точными.
    def slope(w, cols):
        return w + (cols * (1 - r * np.exp(-w[:, None] * cols))).sum(1) / 17

    weights = np.zeros(20)
    positive = slope(weights, z) < 0
    upper = slope(np.ones(20), z) <= 0
    weights[upper] = 1
    inner = positive & ~upper
    if inner.any():
        subset = z[inner]
        lo = np.zeros(len(subset))
        hi = np.ones(len(subset))
        for _ in range(54):
            mid = (lo + hi) / 2
            left = slope(mid, subset) >= 0
            hi[left] = mid[left]
            lo[~left] = mid[~left]
        weights[inner] = (lo + hi) / 2
    return weights


def combine(U, J, F, X, hist):
    weights = _optimal(hist)
    learned = F * np.exp(weights[:, None, None] * _signals(U, F))
    return np.concatenate((U, F * U / J, X * U / J, learned), axis=0)
