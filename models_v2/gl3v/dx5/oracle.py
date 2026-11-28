"""Оракульные границы М17 (Р5-DX; блок п. 7.2): потолок запаса смешивания компонентов. Прогнозом или выбором модели не являются.

Смешивание геометрическое: ln F = Σ w_i ln F_i, w из симплекса (потеря QLIKE выпукла по w — глобальный минимум). Критерий — М17:
вес строки 1/(17·n_бумаги), так что Σ w·L = равновзвешенное среднее по бумагам среднего потерь бумаги. Все веса и калибровки подобраны
на самих оцениваемых строках (знание будущего) — это потолок, не результат. Честная половина — `half_b`: вес подобран на другой половине dev.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

N_TICKERS = 17


def loss(lnrv, lnf):
    """QLIKE = r − ln r − 1, r = rv/F; на логарифмах: e^x − x − 1, x = ln rv − ln F."""
    x = np.asarray(lnrv, float) - np.asarray(lnf, float)
    return np.exp(x) - x - 1.0


def mix(X, a) -> np.ndarray:
    """ln F смеси Σ a_i·X_i — последовательное сложение столбцов (без BLAS: результат не зависит от числа потоков, `--check` побитовый)."""
    out = np.zeros(X.shape[0])
    for i in range(X.shape[1]):
        out = out + X[:, i] * a[i]
    return out


def row_w(tickers) -> np.ndarray:
    """Вес строки в М17: 1/(17·n_бумаги); отказ, если бумаг не 17."""
    t = np.asarray(tickers)
    u, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    if len(u) != N_TICKERS:
        raise ValueError(f"бумаг {len(u)} из {N_TICKERS}: М17 не считается")
    return 1.0 / (N_TICKERS * cnt[inv])


def fit_w(lnrv, X, w) -> np.ndarray:
    """Вес симплекса, минимизирующий Σ w·L(ln rv − X·a): старты — равный вес и вершины; выбор лучшего по значению цели."""
    k = X.shape[1]
    if k == 1:
        return np.ones(1)
    f = lambda a: float(np.sum(w * loss(lnrv, mix(X, a))))  # noqa: E731
    cons = ({"type": "eq", "fun": lambda a: a.sum() - 1.0},)
    best = None
    for s in [np.full(k, 1.0 / k)] + [np.eye(k)[i] for i in range(k)]:
        r = minimize(f, s, method="SLSQP", bounds=[(0, 1)] * k, constraints=cons, options={"ftol": 1e-12, "maxiter": 200})
        a = np.clip(r.x, 0, 1)
        a = a / a.sum()
        if best is None or f(a) < f(best) - 1e-15:
            best = a
    return best


def by_groups(lnrv, X, w, g) -> tuple:
    """Веса по группам `g` (метки): lnF смеси и словарь {метка: вес}."""
    lnf, ws = np.zeros(len(lnrv)), {}
    for lab in sorted(set(g.tolist())):
        m = g == lab
        a = fit_w(lnrv[m], X[m], w[m] / w[m].sum())
        ws[lab] = a
        lnf[m] = mix(X[m], a)
    return lnf, ws


def level_c(lnrv, lnf, w, g=None) -> np.ndarray:
    """Идеальная мультипликативная калибровка: c = Σ w·r / Σ w, r = rv/F (оптимум QLIKE), по группам `g` (None — одна). Возвращает ln c на строку."""
    r = np.exp(np.asarray(lnrv, float) - lnf)
    out = np.zeros(len(r))
    for lab in ([None] if g is None else sorted(set(g.tolist()))):
        m = np.ones(len(r), bool) if g is None else g == lab
        out[m] = np.log(np.sum(w[m] * r[m]) / np.sum(w[m]))
    return out


def m17(L, w) -> float:
    return float(np.sum(w * L))


def half_b(lnrv, X, w, early) -> np.ndarray:
    """Честная половина для постоянного веса: потери строк `early` — по весу, подобранному на остальных строках, и наоборот."""
    L = np.zeros(len(lnrv))
    for m in (early, ~early):
        a = fit_w(lnrv[~m], X[~m], w[~m] / w[~m].sum())
        L[m] = loss(lnrv[m], mix(X[m], a))
    return L


def oracles(lnrv, X, tickers, years, reg, early) -> dict:
    """М17 и данные оракулов (а)–(д) на строках: lnrv (n), X (n×k, ln F компонентов), тикеры, годы, режим (метки), early (первая половина).

    (а) лучший компонент на каждую строку; (б) лучший постоянный вес; (в) вес по бумаге; (г) вес по режиму; (д) (б)+(г) = (г), поверх —
    идеальная калибровка по году (панель) и по году×бумаге; (б-П) честная половина; 'comp' — М17 каждого компонента."""
    w = row_w(tickers)
    Lc = np.column_stack([loss(lnrv, X[:, i]) for i in range(X.shape[1])])
    out = {"comp": [m17(Lc[:, i], w) for i in range(X.shape[1])], "a": m17(Lc.min(axis=1), w)}
    lb, wb = by_groups(lnrv, X, w, np.zeros(len(lnrv), int))
    out["b"], out["w_b"] = m17(loss(lnrv, lb), w), wb[0]
    lc, wc = by_groups(lnrv, X, w, np.asarray(tickers))
    out["c"], out["w_c"] = m17(loss(lnrv, lc), w), wc
    lg, wg = by_groups(lnrv, X, w, np.asarray(reg))
    out["g"], out["w_g"] = m17(loss(lnrv, lg), w), wg
    yrs = np.asarray(years)
    out["d_year"] = m17(loss(lnrv, lg + level_c(lnrv, lg, w, yrs)), w)
    out["d_tick_year"] = m17(loss(lnrv, lg + level_c(lnrv, lg, w, np.char.add(np.asarray(tickers, str), yrs.astype(str)))), w)
    out["b_level_year"] = m17(loss(lnrv, lb + level_c(lnrv, lb, w, yrs)), w)
    out["b_half"] = m17(half_b(lnrv, X, w, early), w)
    return out
