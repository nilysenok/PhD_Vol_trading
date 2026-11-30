"""C11 V1: подгонка по QLIKE (М17-веса 1/n_бумаги) и годовой проход PIT для диагностик v3/v4 (dev, потолок).

Две формы:
- lin: η = off + Z·θ (θ в границах), QLIKE с весами; градиент аналитический: ∂Q/∂η = 1 − y·e^{−η};
- gate: η = Σ_k w_k(x)·L_k, w = softmax(Θ·x) по компонентам (выпуклая смесь ln F горизонтов/моделей), L2 на Θ кроме
  свободных членов логитов; вложение: Θ = 0, логиты a ⇒ постоянные веса softmax(a).
Проход: для года Y ∈ {2018…2021} пул — пары с t⁺ < 1.1.Y (закрытые; эмбарго 22 сессии по построению), прогноз — строки с
годом даты Y; 2017 — запасной ряд (база). Стандартизация признаков — по пулу (ddof 1), обрезка ±4.
`clip_q` — обрезка отношения y/F по квантилю пула в потере (робастная QLIKE, как c_T процедуры R).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

YEARS = (2018, 2019, 2020, 2021)


def weights(tk):
    s = pd.Series(tk)
    w = 1.0 / s.map(s.value_counts()).to_numpy()
    return w / w.sum()


def _q(y, eta, w, cap):
    r = y * np.exp(-eta)
    if cap is not None:
        rc = np.minimum(r, cap)
        loss = rc - np.log(rc) - 1.0
        g = np.where(r < cap, 1.0 - r, 1.0 - cap)  # за обрезкой производная по η как у r = cap (насыщение)
    else:
        loss = r - np.log(r) - 1.0
        g = 1.0 - r
    return float(np.sum(w * loss)), w * g


def fit_lin(y, off, Z, tk, bounds=None, lam=0.0, cap=None):
    w = weights(tk)

    def obj(th):
        eta = off + Z @ th
        v, g = _q(y, eta, w, cap)
        return v + lam * float(th @ th), Z.T @ g + 2 * lam * th

    th0 = np.zeros(Z.shape[1])
    if bounds is not None:
        th0 = np.array([min(max(0.0, lo if lo is not None else -1e9), hi if hi is not None else 1e9) for lo, hi in bounds])
    r = minimize(obj, th0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=2000, ftol=1e-14, gtol=1e-10))
    return r.x


def gate_eta(Lc, X, A):
    z = X @ A.T                      # n × K
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    wk = e / e.sum(1, keepdims=True)
    return (wk * Lc).sum(1), wk


def fit_gate(y, Lc, X, tk, lam=1.0, cap=None, a0=None):
    """Lc — n × K ln F компонент; X — n × J признаки (столбец 0 — единица); A — K × J, строка 0 закреплена нулём."""
    n, K = Lc.shape
    J = X.shape[1]
    w = weights(tk)
    pen = np.ones((K - 1, J))
    pen[:, 0] = 0.0

    def obj(p):
        A = np.vstack([np.zeros(J), p.reshape(K - 1, J)])
        eta, wk = gate_eta(Lc, X, A)
        v, g = _q(y, eta, w, cap)
        dz = wk * (Lc - eta[:, None]) * g[:, None]     # ∂/∂z_k
        grad = (dz.T @ X)[1:]
        P = p.reshape(K - 1, J)
        return v + lam * float(np.sum(pen * P * P)), (grad + 2 * lam * pen * P).ravel()

    p0 = np.zeros((K - 1) * J) if a0 is None else a0
    r = minimize(obj, p0, jac=True, method="L-BFGS-B", options=dict(maxiter=3000, ftol=1e-14, gtol=1e-10))
    return np.vstack([np.zeros(J), r.x.reshape(K - 1, J)])


def stdz(X, pool):
    mu = X[pool].mean(0)
    sd = X[pool].std(0, ddof=1)
    sd[sd == 0] = 1.0
    return np.clip((X - mu) / sd, -4, 4)


def walk(f, y, base, make, plus_one=False, verbose=False):
    """make(pool_mask, rows_mask) → ln F строк rows_mask. plus_one — мутант «закрыто + 1»: пул t⁺ ≤ 31.12.Y (видит год Y)."""
    out = np.asarray(base, float).copy()
    dt = f["date"].to_numpy()
    tp = f["tp"].to_numpy()
    info = {}
    for Y in YEARS:
        jan = np.datetime64(f"{Y}-01-01")
        cut = np.datetime64(f"{Y + 1}-01-01") if plus_one else jan
        pool = tp < cut
        rows = (dt >= jan) & (dt < np.datetime64(f"{Y + 1}-01-01"))
        out[rows], info[Y] = make(pool, rows)
        if verbose:
            print(f"   {Y}: пул {pool.sum()} пар, параметры {info[Y]}")
    return out, info
