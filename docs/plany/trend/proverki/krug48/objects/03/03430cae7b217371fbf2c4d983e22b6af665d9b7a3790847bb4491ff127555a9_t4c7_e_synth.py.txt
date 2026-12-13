"""Синтетика для тестов листа Р5-C7E (проход `t4c7/walk.py`): панель из nt бумаг, сессии — подряд идущие календарные дни, t⁺ = d + h сессий."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c7 import lin as LN
from models_v2.gl3v.t4c7 import walk as W

A = np.array([0.4, -0.3, 0.0, 0.2, -0.1])


def panel(nt=3, n=520, h=1, w=0.0, th=(), amp=0.0, seed=0, shape=40.0, d0="2018-01-01", drop=None, extra_x=1):
    """Rows и истинная поправка g (до S). th — линейные θ при блоках x (столбцы 0..), amp — взаимодействие sign(ℓ·x0) (линейно невидимо).
    Столбцов x: max(len(th), extra_x); лишние — шум. drop — доля выброшенных строк у бумаги 0 (неравные ряды)."""
    rng = np.random.default_rng(seed)
    k = max(len(th), extra_x)
    days = np.datetime64(d0) + np.arange(n)
    tk, i = np.repeat(np.arange(nt), n - h), np.tile(np.arange(n - h), nt)
    N = len(tk)
    ell, z = rng.normal(0, 0.5, N), rng.normal(size=(N, k))
    base = -9.0 + 0.2 * tk + 0.3 * np.sin(np.arange(N) / 50.0)
    g = w * ell + (z[:, :len(th)] @ np.asarray(th, float) if len(th) else 0.0) + amp * np.sign(ell * z[:, 0])
    y = np.exp(base + A[tk] + g) * rng.gamma(shape, 1.0 / shape, N)
    X = z * (1.0 + tk[:, None]) + 2.0 * tk[:, None]                 # сырые единицы разные у бумаг
    keep = np.ones(N, bool) if drop is None else ~((tk == 0) & (rng.random(N) < drop))
    rows = LN.Rows(tk[keep], ell[keep], X[keep], base[keep], y[keep], days[i][keep], days[i + h][keep])
    return rows, np.asarray(g)[keep] if np.ndim(g) else np.zeros(keep.sum())


def month_days(rows, D):
    d = rows.d
    D = np.datetime64(D)
    E = (D.astype("datetime64[M]") + 1).astype("datetime64[ns]")
    return np.flatnonzero((d >= D) & (d < E))


def expected_blocks(rows, D):
    """Независимый расчёт блоков: [(T_b, V_b)], V_b — b-й из трёх последних блоков по min(84, ⌊n/6⌋) дат t⁺, T_b — t⁺ раньше min d блока."""
    P = np.flatnonzero(rows.tp < D)
    u = np.unique(rows.tp[P])
    lb = min(84, len(u) // 6)
    out = []
    for b in range(3):
        g = u[len(u) - lb * (3 - b): len(u) - lb * (2 - b)]
        V = P[(rows.tp[P] >= g[0]) & (rows.tp[P] <= g[-1])]
        out.append((P[rows.tp[P] < rows.d[V].min()], V))
    return P, out


def last_month_starts(rows, k=1):
    return W.refit_dates(rows.d)[-k:]


def mod(rows, mask, **cols):
    """Копия Rows с подменённым столбцом (y, X, ell, base_ln) на строках mask."""
    c = {f: getattr(rows, f).copy() for f in ("tk", "ell", "X", "base_ln", "y", "d", "tp")}
    for f, v in cols.items():
        c[f][mask] = v(c[f][mask]) if callable(v) else v
    return LN.Rows(c["tk"], c["ell"], c["X"], c["base_ln"], c["y"], c["d"], c["tp"])
