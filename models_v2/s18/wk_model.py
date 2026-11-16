"""W3-K, модели формы поправки (карточка `docs/otchety/harj_struct/W3/K/CARD.md`, разд. «Формула»): условное распределение отклонения ε = ln(RV/F⁰) против прямого точечного прогноза.
Статус: DEVELOPMENT / HISTORICAL.
- `std(ZT, ZR)` — стандартизация по T (ddof = 1; sd = 0 → 0), обрезка z̃ в [−4; 4]; -> (XT, XR) со столбцом единиц. Одна функция для всех рядов.
- `fit_dist(X, e)` — гетероскедастичная нормаль ε | x ~ N(xᵀb, exp(2xᵀs)): argmin mean[xᵀs + (ε − xᵀb)²·e^{−2xᵀs}/2] + λ(‖b₁:‖² + ‖s₁:‖²); старт b = МНК, s = (ln sd остатков, 0…). -> (b, s).
- `fit_point(X, U)` — прямой точечный прогноз: argmin mean[U·e^{−xᵀγ} + xᵀγ] + λ‖γ₁:‖² (QLIKE уровня, гамма-КПП); старт γ₀ = ln mean U. -> γ.
- `shape(kind, p, X)`: `dist` — h = xᵀb + exp(2xᵀs)/2 = ln E[e^ε | x] по модели; `loc` — h = xᵀb (масштаб постоянен, K1b); `point` — h = xᵀγ; `const` — h ≡ 0.
- `calibrate(hT, UT, hR)` — ln A_R = k_T + clip(h_R, min h_T, max h_T), k_T = ln mean_T(U·e^{−h}) (QLIKE-оптимальный постоянный множитель при данной форме). Одна функция для всех рядов.
λ = 1e-3, L-BFGS-B (maxiter 1000, ftol 1e-12, gtol 1e-9), детерминировано (без seeds). Оптимизатор не сошёлся или параметры не конечны — SystemExit."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

LAM, ZCLIP = 1e-3, 4.0
OPT = dict(maxiter=1000, ftol=1e-12, gtol=1e-9)
KINDS = ("dist", "loc", "point", "const")


def std(ZT: np.ndarray, ZR: np.ndarray) -> tuple:
    ZT, ZR = np.atleast_2d(ZT), np.atleast_2d(ZR)
    mu, sd = ZT.mean(axis=0), ZT.std(axis=0, ddof=1)
    k = sd > 0
    f = lambda Z: np.clip(np.where(k, (Z - mu) / np.where(k, sd, 1.0), 0.0), -ZCLIP, ZCLIP)  # noqa: E731
    one = lambda Z: np.hstack([np.ones((len(Z), 1)), f(Z)])  # noqa: E731
    return one(ZT), one(ZR)


def _ridge(th: np.ndarray) -> np.ndarray:
    s = th.copy()
    s[0] = 0.0
    return s


def _obj_dist(th, X, e, lam):
    p = X.shape[1]
    b, s = th[:p], th[p:]
    r, ls = e - X @ b, X @ s
    w = np.exp(-2.0 * ls)
    L = np.mean(ls + 0.5 * r * r * w)
    gb = -X.T @ (r * w) / len(e)
    gs = X.T @ (1.0 - r * r * w) / len(e)
    rb, rs = _ridge(b), _ridge(s)
    return float(L + lam * (rb @ rb + rs @ rs)), np.concatenate([gb + 2.0 * lam * rb, gs + 2.0 * lam * rs])


def _obj_point(th, X, U, lam):
    g = X @ th
    q = U * np.exp(-g)
    rg = _ridge(th)
    return float(np.mean(q + g) + lam * rg @ rg), X.T @ (1.0 - q) / len(U) + 2.0 * lam * rg


def _solve(fun, th0, args, what):
    r = minimize(fun, th0, args=args, jac=True, method="L-BFGS-B", options=OPT)
    if not (np.all(np.isfinite(r.x)) and np.isfinite(r.fun)):
        raise SystemExit("wk_model %s: не конечные параметры — отказ" % what)
    if not r.success and np.max(np.abs(fun(r.x, *args)[1])) > 1e-6:
        raise SystemExit("wk_model %s: оптимизатор не сошёлся (%s) — отказ" % (what, r.message))
    return r.x


def fit_dist(X: np.ndarray, e: np.ndarray, lam: float = LAM) -> tuple:
    e = np.asarray(e, float)
    p = X.shape[1]
    b0 = np.linalg.lstsq(X, e, rcond=None)[0]
    s0 = np.zeros(p)
    s0[0] = np.log(max(float(np.std(e - X @ b0)), 1e-6))
    th = _solve(_obj_dist, np.concatenate([b0, s0]), (X, e, lam), "dist")
    return th[:p], th[p:]


def fit_point(X: np.ndarray, U: np.ndarray, lam: float = LAM) -> np.ndarray:
    U = np.asarray(U, float)
    th0 = np.zeros(X.shape[1])
    th0[0] = np.log(np.mean(U))
    return _solve(_obj_point, th0, (X, U, lam), "point")


def shape(kind: str, p, X: np.ndarray) -> np.ndarray:
    if kind == "dist":
        b, s = p
        return X @ b + 0.5 * np.exp(2.0 * (X @ s))
    if kind == "loc":
        return X @ p[0]
    if kind == "point":
        return X @ p
    if kind == "const":
        return np.zeros(len(X))
    raise SystemExit("wk_model: вид формы %r ∉ %s" % (kind, KINDS))


def calibrate(hT: np.ndarray, UT: np.ndarray, hR: np.ndarray) -> tuple:
    """-> (ln A_R, k_T, число строк R с обрезкой формы)."""
    k = float(np.log(np.mean(UT * np.exp(-hT))))
    lo, hi = float(hT.min()), float(hT.max())
    hc = np.clip(hR, lo, hi)
    return k + hc, k, int(np.sum(hc != hR))
