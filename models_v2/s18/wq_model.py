"""W6-Q, подгонка внутренней поправки с раздельной регуляризацией линейной и квадратичной частей (карточка `docs/otchety/harj_struct/W6/Q/CARD.md`, разд. 3–4).
Статус: DEVELOPMENT / HISTORICAL.
Матрица X = [1, z̃₁..₃, z̃₁²/sd_T..z̃₃²/sd_T] (построитель `wp_walk.design(·, "scale")`, z̃ — `wk_model.std`); штраф Σ_j λ_j θ_j², свободный член не штрафуется.
- `lam_vec(lL, lQ, p)` — вектор штрафа для p столбцов: [0, λ_L×3, λ_Q×3] (p = 7) или [0, λ_L×3] (p = 4; квадраты выключены, λ_Q = ∞).
- `fit_point(X, U, lam)` — Q1, QLIKE уровня: argmin mean[U·e^{−Xθ} + Xθ] + Σ λ_j θ_j² (выпуклая цель), метод Ньютона с дроблением шага; останов max |∇| ≤ 1e-12; старт θ₀ = ln mean U.
- `fit_ln(X, e, lam)` — Q2, гребень МНК ln U (σ постоянна; тождество B5 W5-P2): b = (XᵀX/n + 2Λ)⁻¹ Xᵀe/n — замкнутая форма; σ²/2 постоянна и поглощается k_T.
- `fit_ln_sigma(X, e, lam0)` — только для вложения в W5-P2: тот же гребень со штрафом λ₀·σ̂² (эффективный штраф P2), σ̂² = mean r² — неподвижная точка.
Единицы штрафа обоих путей — сжатие стандартизованного столбца s = 1/(1 + 2λ) (у Q1 гессиан ≈ XᵀX/n при E U = 1, у Q2 — XᵀX/n). Не сошлось или не конечно — SystemExit.
λ фиксированы для любого размера пула (цель — среднее по T, сжатие не зависит от n): LAM_L = 0,25, LAM_Q = 0,5 (правило — карточка разд. 4)."""
from __future__ import annotations

import numpy as np

LAM_L, LAM_Q = 0.25, 0.5
TOL_GRAD, MAXIT = 1e-12, 200


def lam_vec(lL: float, lQ: float, p: int) -> np.ndarray:
    if p == 4:
        return np.r_[0.0, np.full(3, lL)]
    if p == 7:
        return np.r_[0.0, np.full(3, lL), np.full(3, lQ)]
    raise SystemExit("wq_model: число столбцов %d ∉ {4, 7}" % p)


def _ok(th: np.ndarray, what: str) -> np.ndarray:
    if not np.all(np.isfinite(th)):
        raise SystemExit("wq_model %s: не конечные параметры — отказ" % what)
    return th


def fit_point(X: np.ndarray, U: np.ndarray, lam: np.ndarray) -> np.ndarray:
    U = np.asarray(U, float)
    n = len(U)
    th = np.zeros(X.shape[1])
    th[0] = np.log(np.mean(U))
    f = lambda t: float(np.mean(U * np.exp(-(X @ t)) + X @ t) + lam @ (t * t))  # noqa: E731
    g = lambda t: X.T @ (1.0 - U * np.exp(-(X @ t))) / n + 2.0 * lam * t  # noqa: E731
    fv, gr = f(th), g(th)
    for _ in range(MAXIT):
        gn = np.max(np.abs(gr))
        if gn <= TOL_GRAD:
            return _ok(th, "point")
        q = U * np.exp(-(X @ th))
        st = np.linalg.solve((X * q[:, None]).T @ X / n + np.diag(2.0 * lam), gr)
        t = 1.0
        while t > 1e-12:     # шаг принят, если цель не выросла или уменьшилась норма градиента (у оптимума f меняется на ошибку округления)
            fn, gnew = f(th - t * st), g(th - t * st)
            if fn <= fv or np.max(np.abs(gnew)) < gn:
                break
            t *= 0.5
        else:
            raise SystemExit("wq_model point: шаг Ньютона не найден (max |∇| %.1e) — отказ" % gn)
        th, fv, gr = th - t * st, fn, gnew
    raise SystemExit("wq_model point: Ньютон не сошёлся за %d итераций (max |∇| > %.0e) — отказ" % (MAXIT, TOL_GRAD))


def fit_ln(X: np.ndarray, e: np.ndarray, lam: np.ndarray) -> np.ndarray:
    n = len(e)
    return _ok(np.linalg.solve(X.T @ X / n + np.diag(2.0 * lam), X.T @ np.asarray(e, float) / n), "ln")


def fit_ln_sigma(X: np.ndarray, e: np.ndarray, lam0: float) -> np.ndarray:
    e = np.asarray(e, float)
    J = np.r_[0.0, np.ones(X.shape[1] - 1)]
    s2 = float(np.var(e))
    for _ in range(MAXIT):
        b = fit_ln(X, e, lam0 * s2 * J)
        s2n = float(np.mean((e - X @ b) ** 2))
        if abs(s2n - s2) <= 1e-15 * max(1.0, s2):
            return b
        s2 = s2n
    raise SystemExit("wq_model ln_sigma: неподвижная точка σ̂² не найдена — отказ")
