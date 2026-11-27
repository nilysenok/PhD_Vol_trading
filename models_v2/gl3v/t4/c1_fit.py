"""Цикл 1 гибрида: числовое ядро ступеней — QLIKE в логарифмах прогноза, веса на симплексе, доверие π, множители уровня L1/L2,
гребневая QLIKE-поправка с оператором S. Чистые функции от массивов, файлов нет.

QLIKE(y, ln F) = y·e^{−ln F} − (ln y − ln F) − 1.
- `fit_simplex(y, L)` — веса ω ≥ 0, Σω = 1 геометрического пула ln F = L·ω (SLSQP, выпуклая задача);
- `fit_pi(y, a, b)` — доверие π ∈ [0, 1] между двумя каналами, ln F = (1 − π)·a + π·b;
- `level_l1(y, lf)` — c* = mean(y/F) (QLIKE-оптимальный постоянный множитель); `level_l2(y, lf)` — s²/2 по ln(y/F), ddof = 1;
- `std_fit/std_apply` — стандартизация по обучению (ddof = 1; sd = 0 → 0), обрезка [−4; 4], NaN → 0 (нейтрально);
- `fit_point(X, U, lam)` — argmin mean[U·e^{−xγ} + xγ] + λ‖γ₁:‖², U = y/F базы; старт γ₀ = ln mean U;
- `apply_s(hT, hR)` — оператор S: ln A = clip(h; min_T h, max_T h) − ln mean_T e^h (среднее поправки по обучению = 1; k_T не применяется).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ZCLIP, LAM = 4.0, 1e-3
OPT = dict(maxiter=1000, ftol=1e-12, gtol=1e-9)


def qlike_ln(y, lf):
    y, lf = np.asarray(y, float), np.asarray(lf, float)
    return y * np.exp(-lf) - (np.log(y) - lf) - 1.0


def fit_simplex(y: np.ndarray, L: np.ndarray) -> np.ndarray:
    k = L.shape[1]

    def f(w):
        u = y * np.exp(-(L @ w))
        return float(np.mean(u + (L @ w) - np.log(y) - 1.0)), (1.0 - u) @ L / len(y)
    r = minimize(lambda w: f(w)[0], np.full(k, 1.0 / k), jac=lambda w: f(w)[1], method="SLSQP", bounds=[(0.0, 1.0)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}],
                 options=dict(maxiter=200, ftol=1e-14))
    if not r.success:
        raise RuntimeError(f"fit_simplex: {r.message}")
    w = np.clip(r.x, 0.0, None)
    return w / w.sum()


def fit_pi(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    r = minimize_scalar(lambda p: float(np.mean(qlike_ln(y, (1 - p) * a + p * b))), bounds=(0.0, 1.0), method="bounded",
                        options=dict(xatol=1e-10))
    return float(r.x)


def level_l1(y: np.ndarray, lf: np.ndarray) -> float:
    return float(np.log(np.mean(y / np.exp(lf))))


def level_l2(y: np.ndarray, lf: np.ndarray) -> float:
    return float(np.var(np.log(y) - lf, ddof=1) / 2.0)


def std_fit(Z: np.ndarray) -> tuple:
    mu = np.nanmean(Z, axis=0)
    sd = np.nanstd(Z, axis=0, ddof=1)
    return mu, sd


def std_apply(Z: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    ok = np.isfinite(sd) & (sd > 0)
    z = np.where(ok, (Z - mu) / np.where(ok, sd, 1.0), 0.0)
    return np.nan_to_num(np.clip(z, -ZCLIP, ZCLIP), nan=0.0)


def fit_point(X: np.ndarray, U: np.ndarray, lam: float = LAM) -> np.ndarray:
    """X — со столбцом единиц первым. Штраф — на все коэффициенты, кроме свободного члена."""
    pen = np.r_[0.0, np.ones(X.shape[1] - 1)]

    def f(g):
        h = X @ g
        e = U * np.exp(-h)
        return float(np.mean(e + h) + lam * np.sum(pen * g ** 2)), X.T @ (1.0 - e) / len(U) + 2 * lam * pen * g
    g0 = np.zeros(X.shape[1])
    g0[0] = np.log(np.mean(U))
    r = minimize(lambda g: f(g)[0], g0, jac=lambda g: f(g)[1], method="L-BFGS-B", options=OPT)
    if not np.isfinite(r.x).all() or not (r.success or np.linalg.norm(f(r.x)[1]) < 1e-6):
        raise RuntimeError(f"fit_point: {r.message}")
    return r.x


def apply_s(hT: np.ndarray, hR: np.ndarray) -> tuple:
    """-> (ln A_R, mean_T A_T). Свойство: mean_T A_T = 1 на применённом множителе (clip на T не меняет h)."""
    lo, hi = float(np.min(hT)), float(np.max(hT))
    k = float(np.log(np.mean(np.exp(np.clip(hT, lo, hi)))))
    return np.clip(hR, lo, hi) - k, float(np.mean(np.exp(np.clip(hT, lo, hi) - k)))
