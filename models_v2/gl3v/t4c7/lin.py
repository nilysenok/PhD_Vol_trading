"""Линейная часть цикла 7: `Design` LIN (ARH7 1.1, разд. 5; карточки C7, K7-7).

h = a_i + w·ℓ + θᵀx̃ (до S). a_i — свободные члены бумаг без штрафа; w ∈ [0, 1] и θ — общие для бумаг; штраф λ·Σθ² только на θ.
Потеря — ρ_κ на уровне итога F = F⁰·e^h: v = ln y − ln F⁰ − h − ln m_i, c_i, m_i, κ_i = c_i/m_i — по бумаге из x0 = y/F⁰ обучающего пула
(`proc_r_loss.clip_stats`), как у `proc_r` (mean ρ_κ + λΣθ²; «/n_T» карточки прочитано как среднее в ρ_κ). Старт 0, L-BFGS-B (maxiter 500, ftol 1e-10) с границами w.
x̃ = clip((x − μ_i)/s_i, ±4), μ_i, s_i — по T_i (ddof = 1), NaN → 0 (Д4: подстановка объявлена). ℓ не стандартизуется: w — доля разрыва.
Протокол Design: `zero()` (θ = 0, w = 0, a = 0 ⇒ h ≡ 0 побитно), `fit(rows_T, lam)`, `h(params, rows)`. Оператор S — `s_op.py`.
Совместимость с `proc_r`: `to_panel` / `lin_cfg` — те же столбцы [a-фиктивные, ℓ, x̃] для `proc_r.fit_month`/`walk` (без границы w и без S по бумаге).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from models_v2.gl3v.common import proc_r as PR
from models_v2.gl3v.common.proc_r_loss import clip_stats

CLIP = 4.0


@dataclass
class Rows:
    tk: np.ndarray       # код бумаги
    ell: np.ndarray      # ℓ = ln(M/F⁰)
    X: np.ndarray        # (n, k) блоки новой информации и r̃, сырые (до стандартизации)
    base_ln: np.ndarray  # ln F⁰
    y: np.ndarray        # RV цели; на строках только для прогноза может быть NaN
    d: np.ndarray = None
    tp: np.ndarray = None

    def __post_init__(self):
        self.tk, self.ell, self.base_ln, self.y = (np.asarray(a) for a in (self.tk, self.ell, self.base_ln, self.y))
        self.X = np.asarray(self.X, float)
        n = len(self.tk)
        if self.X.ndim != 2 or not all(len(a) == n for a in (self.ell, self.X, self.base_ln, self.y)):
            raise ValueError("Rows: длины не совпадают")

    def take(self, idx) -> "Rows":
        s = lambda a: None if a is None else a[idx]  # noqa: E731
        return Rows(self.tk[idx], self.ell[idx], self.X[idx], self.base_ln[idx], self.y[idx], s(self.d), s(self.tp))


@dataclass
class LinParams:
    tks: np.ndarray                 # отсортированные коды бумаг пула T
    a: np.ndarray
    w: float
    theta: np.ndarray
    std: dict = field(default_factory=dict)   # код -> (μ, s)
    cm: dict = field(default_factory=dict)    # код -> (c, m)
    zero: bool = False
    ok: bool = True


def std_stats(X, tk) -> dict:
    out = {}
    for u in np.unique(tk):
        x = X[tk == u]
        if len(x) < 2:
            raise ValueError(f"std_stats: у бумаги {u} меньше двух строк в T")
        with np.errstate(all="ignore"):
            mu, sd = np.nanmean(x, 0), np.nanstd(x, 0, ddof=1)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        out[u] = (mu, np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0))
    return out


def std_apply(std: dict, X, tk) -> np.ndarray:
    out = np.zeros(X.shape)
    for u in np.unique(tk):
        if u not in std:
            raise ValueError(f"std_apply: у бумаги {u} нет статистик T")
        k = tk == u
        out[k] = np.nan_to_num(np.clip((X[k] - std[u][0]) / std[u][1], -CLIP, CLIP), nan=0.0)
    return out


def row_stats(cm: dict, tk) -> tuple:
    """(ln m, ln κ) по строкам из словаря (c, m) бумаг."""
    lnm, lk = np.zeros(len(tk)), np.zeros(len(tk))
    for u in np.unique(tk):
        if u not in cm:
            raise ValueError(f"row_stats: у бумаги {u} нет (c, m)")
        k = tk == u
        lnm[k], lk[k] = np.log(cm[u][1]), np.log(cm[u][0] / cm[u][1])
    return lnm, lk


def ticker_cm(rows: Rows) -> dict:
    """(c, m) по бумаге из x0 = y/F⁰ обучающих строк."""
    x0 = rows.y * np.exp(-rows.base_ln)
    return {u: clip_stats(x0, np.flatnonzero(rows.tk == u)) for u in np.unique(rows.tk)}


def _index(tks, tk) -> np.ndarray:
    pos = np.searchsorted(tks, tk)
    if (pos >= len(tks)).any() or (tks[np.minimum(pos, len(tks) - 1)] != tk).any():
        raise ValueError("у бумаги нет свободного члена: её нет в T")
    return pos


def loss_grad(p, nt, idx, ell, Xs, lnf0, lny, lnm, lk, lam):
    """(потеря, градиент); p = [a (nt), w, θ]. ρ_κ по бумаге: тело e^v − v − 1 при v ≤ ln κ_i, выше — линейно с наклоном κ_i − 1."""
    eta = p[:nt][idx] + p[nt] * ell + Xs @ p[nt + 1:]
    v = lny - lnf0 - eta - lnm
    kap = np.exp(lk)
    body = v <= lk
    r = np.where(body, np.exp(np.minimum(v, lk)) - v - 1.0, (kap - 1.0 - lk) + (kap - 1.0) * (v - lk))
    ge = -np.where(body, np.exp(np.minimum(v, lk)) - 1.0, kap - 1.0) / len(v)
    th = p[nt + 1:]
    g = np.concatenate([np.bincount(idx, ge, nt), [ge @ ell], Xs.T @ ge + 2.0 * lam * th])
    return float(r.mean() + lam * th @ th), g


class LinDesign:
    def __init__(self, use_ell: bool = True):
        self.use_ell = use_ell      # False: w ≡ 0 (диагностика D1H)

    def zero(self, k: int = 0) -> LinParams:
        return LinParams(np.array([]), np.array([]), 0.0, np.zeros(k), zero=True)

    def fit(self, rows: Rows, lam: float, maxiter: int = 500) -> LinParams:
        if not np.isfinite(rows.y).all() or (rows.y <= 0).any() or len(rows.tk) == 0:
            raise ValueError("fit: нужны конечные y > 0")
        tks, idx = np.unique(rows.tk, return_inverse=True)
        std = std_stats(rows.X, rows.tk)
        Xs = std_apply(std, rows.X, rows.tk)
        cm = ticker_cm(rows)
        lnm, lk = row_stats(cm, rows.tk)
        nt, k = len(tks), rows.X.shape[1]
        bnd = [(None, None)] * nt + [(0.0, 1.0 if self.use_ell else 0.0)] + [(None, None)] * k
        args = (nt, idx, rows.ell, Xs, rows.base_ln, np.log(rows.y), lnm, lk, lam)
        res = minimize(loss_grad, np.zeros(nt + 1 + k), args=args, jac=True, method="L-BFGS-B", bounds=bnd,
                       options=dict(maxiter=maxiter, ftol=1e-10))
        return LinParams(tks, res.x[:nt], float(res.x[nt]), res.x[nt + 1:], std, cm, ok=bool(res.success))

    def xs(self, params: LinParams, rows: Rows) -> np.ndarray:
        return np.zeros(rows.X.shape) if params.zero else std_apply(params.std, rows.X, rows.tk)

    def h(self, params: LinParams, rows: Rows) -> np.ndarray:
        """h до S. θ = 0 и w = 0 (`zero()`) — нули побитно."""
        if params.zero:
            return np.zeros(len(rows.tk))
        return params.a[_index(params.tks, rows.tk)] + params.w * rows.ell + self.xs(params, rows) @ params.theta


def to_panel(rows: Rows) -> PR.Panel:
    """Панель `proc_r` с теми же столбцами: [фиктивные бумаг (без штрафа), ℓ (без штрафа), x̃]. rows.X должен быть уже стандартизован."""
    tks, idx = np.unique(rows.tk, return_inverse=True)
    dummies = np.eye(len(tks))[idx]
    return PR.Panel(np.column_stack([dummies, rows.ell, rows.X]), rows.base_ln, rows.y, rows.d, rows.tp, rows.tk)


def lin_cfg(nt: int, k: int, **kw) -> PR.Cfg:
    """Cfg для `proc_r.fit_month`/`walk` над `to_panel`: штраф только на x̃, стандартизации и S внутри proc_r нет."""
    pen = np.concatenate([np.zeros(nt + 1), np.ones(k)])
    return PR.Cfg(std="none", pen=pen, **kw)
