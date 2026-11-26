"""T1: оценка и прогноз ln RV для вариантов К0, К4 (веса), К5 (неоднородность). Прогноз всегда X@coef + intercept
(одна арифметика для пула и К5c при γ=0 — вложение побитно)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression

MIN_TICKER = 30  # потикерная оценка: меньше наблюдений — коэффициенты пула (раскрыто в отчёте)


def ols(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple:
    """МНК (sklearn, как в диссертации); с весами — sample_weight (К4-EW). Возвращает (coef, intercept)."""
    m = LinearRegression().fit(X, y, sample_weight=w)
    return m.coef_.copy(), float(m.intercept_)


def pred(coef: np.ndarray, icpt, X: np.ndarray) -> np.ndarray:
    return X @ coef + icpt


def _per_ticker(X, y, tk, w):
    """OLS по каждой бумаге с достаточным числом строк: {ticker: (coef, icpt, sigma2, (Z'Z)^-1 diag)}."""
    out = {}
    for t in np.unique(tk):
        i = tk == t
        n, p = int(i.sum()), X.shape[1] + 1
        if n < max(MIN_TICKER, 2 * p):
            continue
        Z = np.column_stack([X[i], np.ones(n)])
        b, *_ = np.linalg.lstsq(Z, y[i], rcond=None)
        s2 = float(((y[i] - Z @ b) ** 2).sum() / (n - p))
        out[t] = (b[:-1], float(b[-1]), s2, np.diag(np.linalg.inv(Z.T @ Z)))
    return out


def eb_gamma(pt: dict) -> tuple:
    """Параметры сжатия К5c по формуле карточки: τ²_k = max(0, Σ(β_ik−β̄_k)²/(m−1) − Σv_ik/m), v_ik = σ²_i·[(Z'Z)^-1]_kk;
    γ_ik = max(0, τ²_k/(τ²_k + v_ik)). Возвращает (список бумаг, B (m×p+1), γ (m×p+1))."""
    ts = sorted(pt)
    B = np.array([np.append(pt[t][0], pt[t][1]) for t in ts])
    V = np.array([pt[t][2] * pt[t][3] for t in ts])  # порядок: коэффициенты…, константа
    m = len(ts)
    tau2 = np.maximum(0.0, ((B - B.mean(0)) ** 2).sum(0) / (m - 1) - V.sum(0) / m)
    gam = np.maximum(0.0, tau2 / np.where(tau2 + V > 0, tau2 + V, 1.0))
    return ts, B, gam


def fit(X, y, tk, het: str = "pool", w=None, gamma_scale: float = 1.0) -> dict:
    """Модель шага. het: pool | fe (общие наклоны, свой свободный член) | tick (потикерная) | eb (сжатие к пулу).
    gamma_scale — только для теста вложения (0 → пул, ≥1 с γ=1 → потикерная)."""
    coef, ic = ols(X, y, w)
    mod = {"het": het, "pool": (coef, ic), "t": {}}
    if het == "pool":
        return mod
    if het == "fe":
        ts = np.unique(tk)
        Z = np.hstack([X, (tk[:, None] == ts[None, :]).astype(float)])
        b, *_ = np.linalg.lstsq(Z, y, rcond=None)
        mod["t"] = {t: (b[:X.shape[1]], float(b[X.shape[1] + j])) for j, t in enumerate(ts)}
        return mod
    pt = _per_ticker(X, y, tk, w)
    if het == "tick":
        mod["t"] = {t: (v[0], v[1]) for t, v in pt.items()}
    elif het == "eb":
        ts, B, gam = eb_gamma(pt)
        P = np.append(coef, ic)
        for j, t in enumerate(ts):
            b = P + gamma_scale * gam[j] * (B[j] - P)
            mod["t"][t] = (b[:-1], float(b[-1]))
    else:
        raise ValueError(f"het {het!r}")
    return mod


def predict(mod: dict, X, tk) -> np.ndarray:
    """Прогноз ln RV; бумага без своих параметров — параметры пула."""
    if mod["het"] == "pool":
        return pred(*mod["pool"], X)
    out = pred(*mod["pool"], X)
    for t, (c, i) in mod["t"].items():
        r = tk == t
        if r.any():
            out[r] = pred(c, i, X[r])
    return out
