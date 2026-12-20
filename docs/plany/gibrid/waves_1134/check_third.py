"""Независимый расчёт 1234–1283 с фиксированным сдвигом в пятой группе."""

import numpy as np

if __package__:
    from .check_next import _KEYS, _minimize
else:
    from check_next import _KEYS, _minimize


def _design(x, J, U, V):
    A = np.stack([x[name] for name in _KEYS], dtype=np.float64)
    profile = np.log(J / A) + np.log((A / J).mean(axis=-1, keepdims=True))
    t = np.log(U / J)
    common = t.mean(axis=-1, keepdims=True)
    # A exp(o) служит опорой и в r, и в выдаче. Смещение не штрафуется.
    base = np.concatenate((A, A, A, A, A * J / U))
    first = np.concatenate((np.zeros_like(A), profile, profile, profile, profile))
    second = np.concatenate([np.broadcast_to(z, A.shape)
                             for z in (t, common, t - common, np.log(V / J), 0.)])
    return base, first, second


def combine(x, J, U, V, hist):
    samples = []
    for old, j, u, v, y in hist:
        keep = y > 0
        if keep.any():
            base, first, second = _design(old, j, u, v)
            samples.append((first[:, keep], second[:, keep], y[keep] / base[:, keep]))
    coef = np.zeros((50, 2))
    if samples:
        arrays = (np.ascontiguousarray(np.concatenate(blocks, axis=1))
                  for blocks in zip(*samples))
        coef = _minimize(*arrays)
    base, first, second = _design(x, J, U, V)
    move = coef[:, 0, None, None] * first + coef[:, 1, None, None] * second
    return base * np.exp(move), coef
