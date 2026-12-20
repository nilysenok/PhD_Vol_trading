"""Два признака разброса остальных 24 прогнозов по каждой бумаге и дате."""

import numpy as np

if __package__:
    from .check_next import _minimize
else:
    from check_next import _minimize


def _design(K, V):
    logs = np.log(np.asarray(V, dtype=np.float64))
    z = np.log(V / K)
    u = np.empty((50, *K.shape))
    for j in range(25):
        # Центрируем только оставшиеся 24 выпуска. Общий масштаб сокращается.
        peers = np.delete(logs, j, axis=0)
        peers -= peers[0:1].copy()
        peers -= peers.mean(axis=0)
        # exp(peers) = V_i/G, exp(-peers) = G/V_i.
        u[j] = np.log1p(np.expm1(peers).mean(axis=0))
        u[25 + j] = np.log1p(np.expm1(-peers).mean(axis=0))
    return np.concatenate((z, z)), u


def combine(K, V, hist):
    samples = []
    for old, controls, y in hist:
        keep = y > 0
        if keep.any():
            z, u = _design(old[keep], controls[:, keep])
            samples.append((z, u, y[keep] / old[keep]))
    coef = np.zeros((50, 2))
    if samples:
        z, u, r = (np.concatenate(parts, axis=-1) for parts in zip(*samples))
        coef = _minimize(np.ascontiguousarray(z), np.ascontiguousarray(u),
                         np.broadcast_to(r, z.shape))
    z, u = _design(K, V)
    move = coef[:, 0, None, None] * z + coef[:, 1, None, None] * u
    return K * np.exp(move), coef
