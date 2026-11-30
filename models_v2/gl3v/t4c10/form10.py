"""Р7-K10, K10-1: формы поправки g цикла 10 (ARH10 разд. 1.1): ln F = ln F_опоры + g(x̃), g без свободного члена (уровень задаёт только опора, урок (120)).

LIN: g = clip(θᵀx̃, ±1,5), θ — гамма-GLM с лог-связью (потеря QLIKE y·e^{−η} + η, η = ln F_опоры + g), веса строк 1/n_i бумаги в пуле, штраф λ‖θ‖², L-BFGS-B от нуля.
x̃ — стандартизация ПО БУМАГЕ на строках пула обучения (среднее, sd с ddof = 1; sd < 1e-12 или нет значения — 1), обрезка ±4, NaN → 0 (Д4).
GBM: LightGBM `gamma`, `init_score` = ln F_опоры, параметры фиксированы (`GBM_P`), сырые признаки (NaN — родной пропуск LightGBM); g = clip(сумма деревьев, ±1,5) на первых n деревьях.
Вложение: θ = 0 (или 0 деревьев) ⇒ g ≡ 0 ⇒ ln F = ln F_опоры побитно. Ничего не пишет."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

CLIP, ZCLIP = 1.5, 4.0
LAMS = (10.0, 1.0, 1e-1, 1e-2, 1e-3)                     # от сильного сжатия к слабому; θ = 0 — всегда отдельная точка правила R
TREES = (50, 100, 200, 400)
GBM_P = dict(objective="gamma", learning_rate=0.03, num_leaves=7, min_data_in_leaf=400, feature_fraction=0.8, lambda_l2=10.0, num_threads=2,
             deterministic=True, force_row_wise=True, verbose=-1, seed=42)


def weights(tk) -> np.ndarray:
    """Веса строк 1/n_i по бумагам пула (М17-свёртка: каждая бумага — одна доля)."""
    tk = np.asarray(tk)
    cnt = np.bincount(tk)
    return 1.0 / cnt[tk]


def std_fit(X, tk) -> dict:
    """Среднее и sd (ddof = 1) по каждой бумаге на строках обучения; бумага с одной строкой в словарь не входит (её z = 0)."""
    X, tk, st = np.asarray(X, float), np.asarray(tk), {}
    for t in np.unique(tk):
        r = tk == t
        mu = np.nanmean(X[r], axis=0)
        sd = np.nanstd(X[r], axis=0, ddof=1) if r.sum() > 1 else np.ones(X.shape[1])
        st[t] = (np.where(np.isfinite(mu), mu, 0.0), np.where(~np.isfinite(sd) | (sd < 1e-12), 1.0, sd))
    return st


def std_apply(X, tk, st: dict) -> np.ndarray:
    """z = clip((x − μ_i)/sd_i, ±4); NaN → 0."""
    X, tk = np.asarray(X, float), np.asarray(tk)
    Z = np.zeros_like(X)
    for t, (mu, sd) in st.items():
        r = tk == t
        Z[r] = np.clip((X[r] - mu) / sd, -ZCLIP, ZCLIP)
    Z[~np.isfinite(Z)] = 0.0
    return Z


def lin_fit(Z, off, y, w, lam: float) -> np.ndarray:
    """θ: min Σ w (y·e^{−η} + η) + λ‖θ‖², η = off + clip(Zθ, ±1,5); w нормируются на сумму 1."""
    Z, off, y = np.asarray(Z, float), np.asarray(off, float), np.asarray(y, float)
    w = np.asarray(w, float) / np.sum(w)

    def fg(b):
        s = Z @ b
        g = np.clip(s, -CLIP, CLIP)
        e = y * np.exp(-(off + g))
        r = w * (1.0 - e) * (np.abs(s) < CLIP)
        return float(np.sum(w * (e + g))) + lam * float(b @ b), Z.T @ r + 2 * lam * b

    return minimize(fg, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x


def lin_g(Z, theta) -> np.ndarray:
    return np.clip(np.asarray(Z, float) @ np.asarray(theta, float), -CLIP, CLIP)


def gbm_fit(X, y, w, off, n_trees: int):
    ds = lgb.Dataset(np.asarray(X, float), np.asarray(y, float), weight=np.asarray(w, float), init_score=np.asarray(off, float), free_raw_data=False)
    return lgb.train(GBM_P, ds, num_boost_round=int(n_trees))


def gbm_g(bst, X, n: int | None = None) -> np.ndarray:
    """g на первых n деревьях (None — все); 0 деревьев — g ≡ 0 (опора побитно)."""
    if n == 0:
        return np.zeros(len(X))
    return np.clip(bst.predict(np.asarray(X, float), num_iteration=n, raw_score=True), -CLIP, CLIP)
