"""T1 цикл 2, К7a: оценка ln F = x'β + a_бумаги минимизацией QLIKE (общие наклоны, свой свободный член — спецификация К5a).
Потеря на пару: exp(y − m) + m, y = ln(RV + 1e-10) (QLIKE с точностью до константы), m = Zθ. Выпуклая; метод Ньютона с возвратом."""
from __future__ import annotations

import numpy as np

MAXIT, GTOL = 200, 1e-8  # ‖∇‖∞ < 1e-8 (градиент средней потери, масштаб ~1); 1e-10 недостижимо при почти коллинеарных столбцах скачков
RIDGE = 1e-10  # относительный ридж в шаге Ньютона (почти коллинеарные jump / jump_annualized); оптимум не смещает


def loss(Z, y, th) -> float:
    m = Z @ th
    return float(np.mean(np.exp(y - m) + m))


def qlike_newton(Z: np.ndarray, y: np.ndarray, th0: np.ndarray) -> tuple:
    """Минимум средней потери по θ. Возвращает (θ, число итераций, ‖градиент‖∞); не сошёлся — RuntimeError (не подавляется)."""
    th, n = th0.copy(), len(y)
    for it in range(MAXIT):
        m = Z @ th
        e = np.exp(y - m)
        g = Z.T @ (1.0 - e) / n
        if np.abs(g).max() < GTOL:
            return th, it, float(np.abs(g).max())
        H = (Z * e[:, None]).T @ Z / n
        H += RIDGE * np.trace(H) / H.shape[0] * np.eye(H.shape[0])
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        f0, t = loss(Z, y, th), 1.0
        while loss(Z, y, th - t * step) > f0 - 1e-4 * t * float(g @ step) and t > 1e-12:
            t *= 0.5
        if t <= 1e-12:  # шаг не уменьшает потерю: допустимо только на пределе точности градиента
            if np.abs(g).max() > 1e-7:
                raise RuntimeError(f"QLIKE-оценка остановилась с ‖g‖∞ = {np.abs(g).max():.3e}")
            return th, it, float(np.abs(g).max())
        th = th - t * step
    raise RuntimeError(f"QLIKE-оценка не сошлась за {MAXIT} итераций, ‖g‖∞ = {np.abs(g).max():.3e}")


def fit_fe_weighted(X: np.ndarray, y: np.ndarray, tk: np.ndarray, w: np.ndarray) -> dict:
    """К5a со взвешенным МНК (К4-EW над К5a): общие наклоны, свой свободный член бумаги, веса w наблюдений.
    t1.fit.fit('fe') веса игнорирует (веса есть только в пуловой ветке) — для EW над К5a нужен этот путь. При w ≡ 1 = t1.fit.fit('fe') побитно."""
    from models_v2.gl3v.t1 import fit as f1
    coef, ic = f1.ols(X, y, w)
    ts = np.unique(tk)
    Z = np.hstack([X, (tk[:, None] == ts[None, :]).astype(float)])
    sw = np.sqrt(w)
    b, *_ = np.linalg.lstsq(Z * sw[:, None], y * sw, rcond=None)
    p = X.shape[1]
    return {"het": "fe", "pool": (coef, ic), "t": {t: (b[:p], float(b[p + j])) for j, t in enumerate(ts)}}


def design(X: np.ndarray, tk: np.ndarray, mu=None, sd=None, ts=None) -> tuple:
    """Матрица [стандартизованные X | дамми бумаг]. Параметры стандартизации и список бумаг — по обучению (передаются при прогнозе)."""
    mu = X.mean(0) if mu is None else mu
    sd = X.std(0) if sd is None else sd
    sd = np.where(sd > 1e-12, sd, 1.0)
    ts = np.unique(tk) if ts is None else ts
    return np.hstack([(X - mu) / sd, (tk[:, None] == ts[None, :]).astype(float)]), mu, sd, ts


def fit_qlike(X: np.ndarray, y: np.ndarray, tk: np.ndarray) -> dict:
    """Модель шага в формате t1.fit.fit (het='fe'): {'het','pool','t':{тикер: (наклоны, свободный член)}} — совместима с t1.fit.predict."""
    Z, mu, sd, ts = design(X, tk)
    th0 = np.linalg.lstsq(Z, y, rcond=None)[0]  # старт — МНК с теми же регрессорами
    th, it, gn = qlike_newton(Z, y, th0)
    p = X.shape[1]
    coef = th[:p] / sd
    ic = th[p:] - float(coef @ mu)  # m = Σ(b/sd)·x + (c_t − Σ b·mu/sd)
    mod = {"het": "fe", "pool": (coef, float(ic.mean())), "t": {t: (coef, float(c)) for t, c in zip(ts, ic)}, "iters": it, "gnorm": gn}
    return mod
