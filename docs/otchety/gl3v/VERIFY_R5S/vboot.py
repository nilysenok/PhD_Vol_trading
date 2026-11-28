"""Р5-VERS: решение (42) — потеря и верхняя граница 90 % (совместный стационарный бутстрап по датам, Политис–Романо, циркулярный).

Λ* = 100·(М17_a*/М17_b* − 1): в каждой выборке — средняя потеря бумаги по выбранным датам (с кратностями), затем среднее по 17.
Два генератора: `replica` — тот же порядок вызовов генератора, что объявлен в карточках (seed 2811, B = 2000, пачки по 500) —
сверка арифметики; `own` — собственный цикл блоков (геометрическая длина, равномерный старт) и свой seed — независимая оценка.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def wide(L: pd.DataFrame):
    dates = np.sort(L["date"].unique())
    tick = np.sort(L["ticker"].unique())
    r, c = np.searchsorted(dates, L["date"].to_numpy()), np.searchsorted(tick, L["ticker"].to_numpy())
    A, Bm, P = (np.zeros((len(dates), len(tick))) for _ in range(3))
    A[r, c], Bm[r, c], P[r, c] = L["a"].to_numpy(float), L["b"].to_numpy(float), 1.0
    return A, Bm, P


def block(h: int) -> int:
    return max(22, 2 * h)


def _lam(W, A, Bm, P):
    cnt = W @ P
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100.0 * (((W @ A) / cnt).mean(axis=1) / ((W @ Bm) / cnt).mean(axis=1) - 1.0)


def lam_replica(L, h, B=2000, seed=2811, chunk=500):
    A, Bm, P = wide(L)
    T = A.shape[0]
    rng, pos, out = np.random.default_rng(seed), np.arange(A.shape[0]), []
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        new = rng.random((c, T)) < 1.0 / block(h)
        new[:, 0] = True
        start = rng.integers(0, T, size=(c, T))
        last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
        idx = (np.take_along_axis(start, last, axis=1) + (pos - last)) % T
        W = np.stack([np.bincount(r, minlength=T) for r in idx]).astype(float)
        out.append(_lam(W, A, Bm, P))
    return np.concatenate(out)


def lam_own(L, h, B=2000, seed=1, chunk=1000):
    A, Bm, P = wide(L)
    T = A.shape[0]
    rng, p, out = np.random.default_rng(seed), 1.0 / block(h), []
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        W = np.zeros((c, T))
        for b in range(c):
            n = 0
            while n < T:
                ln = min(int(rng.geometric(p)), T - n)
                W[b] += np.bincount((int(rng.integers(0, T)) + np.arange(ln)) % T, minlength=T)
                n += ln
        out.append(_lam(W, A, Bm, P))
    return np.concatenate(out)


def p90(lam):
    ok = np.isfinite(lam)
    return float(np.percentile(lam[ok], 90)), int((~ok).sum())


def decision(L: pd.DataFrame, h: int, own_seeds=(101, 102, 103, 104, 105), big=20000) -> dict:
    """Потеря, граница по replica (2811, B = 2000), по own (5 seed по 2000: среднее и σ MC) и по own B = 20000."""
    loss = 100.0 * (L.groupby("ticker")["a"].mean().mean() / L.groupby("ticker")["b"].mean().mean() - 1.0)
    rep, nrep = p90(lam_replica(L, h))
    own = [p90(lam_own(L, h, 2000, s))[0] for s in own_seeds]
    big_v = p90(lam_own(L, h, big, 7))[0]
    return {"loss": float(loss), "up_replica": rep, "n_invalid": nrep, "up_own_mean": float(np.mean(own)), "up_own_sd": float(np.std(own, ddof=1)),
            "up_own_big": big_v}


def verdict(loss: float, up: float) -> bool:
    return bool(loss <= 0.5 and up <= 1.0)
