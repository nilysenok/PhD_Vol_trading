"""Процедура R серий S, общий модуль главы 3 (Р5-RPORT, толкование (104)). Часть 1: потеря, подгонка, оператор S.
Статус: DEVELOPMENT. Реализация независимая (numpy), источник спецификации — `models_v2/s18/r_loss.py` и `ws_model.py`; те файлы не импортируются.

Поправка линейна по признакам: g = X·θ, итоговый прогноз ln F = ln F⁰ + g (ln F⁰ — ядро и слои, заморожены).
- `Q` = 0,99 — `r_loss.py:29`; `GRID` = (1e-1, 1e-2, 1e-3) — `r_loss.py:29` (θ = 0 — вложенный контроль, вне списка λ).
- `ell(y, lnf)` — обычная QLIKE уровня F, `r_loss.py:143-145`; `clip_stats(x0, T)` — c = квантиль 0,99 линейный, m = mean min(x0, c), по парам T, `r_loss.py:79-82`.
- `rho(u, κ)` — `r_loss.py:85-89`; потеря «R» = mean ρ_κ(ln y − ln F − ln m), κ = c/m, + λΣθ², `r_loss.py:107-116`; «plain» — обычная QLIKE (c = ∞, m = 1); «Rm1» — m := 1, обрезка c сохранена (`r_walk.py:62-68`).
- `fit(...)`: L-BFGS-B (maxiter 500, ftol 1e-10, `r_loss.py:133`), старт θ = 0, аналитический градиент; потеря выпукла по θ, перезапусков не нужно.
- `lme`, `s_final(hT, hR)` — оператор S, `ws_model.py:21-30`: ln A_R = clip(h_R; min_T h, max_T h) − ln mean_T e^h, всё по пулу T."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

Q = 0.99
GRID = (1e-1, 1e-2, 1e-3)


def ell(y, lnf) -> np.ndarray:
    y, lnf = np.asarray(y, float), np.asarray(lnf, float)
    return y * np.exp(-lnf) + lnf - np.log(y) - 1.0


def clip_stats(x0, T) -> tuple:
    p = np.asarray(x0, float)[np.asarray(T)]
    c = float(np.quantile(p, Q))
    return c, float(np.mean(np.minimum(p, c)))


def stats_of(x0, T, mode: str) -> tuple:
    """(c, m) обучающего пула T по режиму потери."""
    if mode == "Rm1":
        return clip_stats(x0, T)[0], 1.0
    return clip_stats(x0, T) if mode == "R" else (float("inf"), 1.0)


def rho(u, kappa: float) -> np.ndarray:
    u = np.asarray(u, float)
    lk = math.log(kappa)
    body = np.exp(np.minimum(u, lk)) - u - 1.0
    tail = (kappa - 1.0 - lk) + (kappa - 1.0) * (u - lk)
    return np.where(u <= lk, body, tail)


def loss_grad(th, X, lnf0, lny, lam: float, c: float, m: float, mode: str = "R", pen=None) -> tuple:
    """(потеря, градиент по θ). pen — маска штрафуемых столбцов (по умолчанию все)."""
    u = lny - lnf0 - X @ th
    if mode == "plain" or not math.isfinite(c):
        r, dr = np.exp(u) - u - 1.0, np.exp(u) - 1.0
    else:
        lk, v = math.log(c / m), u - math.log(m)
        r = rho(v, c / m)
        dr = np.where(v <= lk, np.exp(np.minimum(v, lk)) - 1.0, c / m - 1.0)
    w = np.ones(len(th)) if pen is None else np.asarray(pen, float)
    return float(r.mean() + lam * np.sum(w * th * th)), -(X.T @ dr) / len(u) + 2.0 * lam * w * th


def fit(X, lnf0, y, lam: float, c: float, m: float, mode: str = "R", pen=None, maxiter: int = 500) -> np.ndarray:
    lny = np.log(np.asarray(y, float))
    fun = lambda th: loss_grad(th, X, lnf0, lny, lam, c, m, mode, pen)  # noqa: E731
    return minimize(fun, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-10)).x


def lme(h) -> float:
    h = np.asarray(h, float)
    c = float(h.max())
    return c + float(np.log(np.mean(np.exp(h - c))))


def s_final(hT, hR) -> np.ndarray:
    """ln A_R: обрезка по границам h_T и вычитание ln mean_T e^{h_T}; mean_T e^{ln A_T} = 1."""
    hT = np.asarray(hT, float)
    return np.clip(hR, float(hT.min()), float(hT.max())) - lme(hT)
