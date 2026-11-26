"""Статистика: DM (простое по пулу, Ньюи–Уэст по дневному ряду, Дрисколл–Края), блочный бутстрап, Холм, MCS.

Знак: d = потеря(base) − потеря(alt); положительное t — alt лучше base. Односторонний p — в сторону
«alt лучше». Референсное распределение — нормальное (как в диссертации).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps


def _p(t: float) -> dict:
    """Двусторонний и односторонний (alt лучше: t > 0) p по N(0,1)."""
    return {"p2": float(2 * sps.norm.sf(abs(t))), "p1": float(sps.norm.sf(t))}


def lag_for(h: int) -> int:
    """Лаг Ньюи–Уэста по горизонту: max(h − 1, 1)."""
    return max(h - 1, 1)


def auto_lag(T: int) -> int:
    """Автоматический лаг Ньюи–Уэста (1994): floor(4·(T/100)^(2/9))."""
    return int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))


def _lrv(x: np.ndarray, lag: int) -> float:
    """Долгосрочная дисперсия Бартлетта как в `dm_test` диссертации (и в А1): γ0 = var(x, ddof=1),
    γ_k = cov(x[k:], x[:-k]) (ddof=1, подвыборки центрируются отдельно); LRV = γ0 + 2Σ_{k=1..lag}(1 − k/(lag+1))γ_k.
    Отличие от учебного Ньюи–Уэста (1/T, общее среднее) — в третьем знаке t (А1: 4,1891 против 4,1901)."""
    v = float(np.var(x, ddof=1))
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        cov = float(np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1))
        v += 2 * (1 - k / (lag + 1)) * cov
    return v


def t_simple(d: np.ndarray) -> dict:
    """Простое t по пулу строк: mean/(std_{ddof=1}/√n), без поправки на зависимость (как в диссертации)."""
    d = np.asarray(d, dtype=float)
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    return {"t": t, **_p(t)}


def t_nw(x: np.ndarray, lag: int) -> dict:
    """t Ньюи–Уэста для среднего ряда x с лагом lag: mean/√(LRV/T). lag=0 — без поправки."""
    x = np.asarray(x, dtype=float)
    lrv = _lrv(x, lag)
    t = float(x.mean() / np.sqrt(lrv / len(x)))
    return {"t": t, "lag": lag, **_p(t)}


def daily_diff(L: pd.DataFrame, base: str, alt: str) -> pd.Series:
    """Дневной ряд средней по бумагам разности потерь: mean_i [loss_base − loss_alt], индекс — даты по возрастанию."""
    return (L[base] - L[alt]).groupby(L["date"]).mean().sort_index()


def t_dk(L: pd.DataFrame, base: str, alt: str, lag: int) -> dict:
    """t Дрисколла–Края для среднего разности по строкам: g_t = Σ_i (d_it − μ), var(μ) = T·LRV(g)/N²."""
    d = (L[base] - L[alt]).to_numpy()
    mu = d.mean()
    g = pd.Series(d - mu).groupby(L["date"].to_numpy()).sum().sort_index().to_numpy()
    var = len(g) * _lrv(g, lag) / len(d) ** 2
    t = float(mu / np.sqrt(var))
    return {"t": t, "lag": lag, **_p(t)}


def dm(L: pd.DataFrame, base: str, alt: str, h: int) -> dict:
    """Сводка DM alt против base: simple (пул строк), nw (лаг max(h−1,1), дневной ряд), nw_auto, dk."""
    d = (L[base] - L[alt]).to_numpy()
    x = daily_diff(L, base, alt).to_numpy()
    return {"n": len(d), "T": len(x), "mean_diff": float(d.mean()), "simple": t_simple(d),
            "nw": t_nw(x, lag_for(h)), "nw_auto": t_nw(x, auto_lag(len(x))), "dk": t_dk(L, base, alt, lag_for(h))}


def _circ_idx(T: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Индексы циркулярного блочного бутстрапа длины T из блоков длины block."""
    nb = -(-T // block)
    starts = rng.integers(0, T, nb)
    return ((starts[:, None] + np.arange(block)[None, :]) % T).ravel()[:T]


def boot_ci(L: pd.DataFrame, a: str, b: str, h: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Блочный бутстрап по датам (блок max(h,10)) для пула D2 по всем строкам L: преимущество A над B, %
    ((1 − Q_A/Q_B)·100) и разность Q_B − Q_A. Интервалы процентильные 90 % и 95 %."""
    g = L.groupby("date")
    sa, sb, n = g[a].sum().to_numpy(), g[b].sum().to_numpy(), g[a].size().to_numpy().astype(float)
    T, block = len(n), max(h, 10)
    rng = np.random.default_rng(seed)
    rel, diff = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        ix = _circ_idx(T, block, rng)
        qa, qb = sa[ix].sum() / n[ix].sum(), sb[ix].sum() / n[ix].sum()
        rel[i], diff[i] = (1 - qa / qb) * 100, qb - qa
    qa0, qb0 = sa.sum() / n.sum(), sb.sum() / n.sum()
    out = {"rel": (1 - qa0 / qb0) * 100, "diff": qb0 - qa0, "block": block, "n_boot": n_boot}
    for name, arr in (("rel", rel), ("diff", diff)):
        for lvl in (90, 95):
            lo, hi = np.percentile(arr, [(100 - lvl) / 2, 100 - (100 - lvl) / 2])
            out[f"{name}_lo{lvl}"], out[f"{name}_hi{lvl}"] = float(lo), float(hi)
    return out


def holm(p, m: int | None = None) -> np.ndarray:
    """Поправка Холма: p_adj_(j) = max_{i<=j} min(1, (m − i + 1)·p_(i)), порядок возвращается исходный.

    m — число всех гипотез семейства (по умолчанию len(p)); m > len(p) — поправка на историю поиска
    (непроверенные гипотезы считаются с p = 1).
    """
    p = np.asarray(p, dtype=float)
    k = len(p)
    m = k if m is None else m
    if m < k:
        raise ValueError("m меньше числа p")
    order = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, (m - np.arange(k)) * p[order])
    adj = np.maximum.accumulate(adj)
    out = np.empty(k)
    out[order] = adj
    return out


def mcs(losses: pd.DataFrame, block: int = 10, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Model Confidence Set (Hansen–Lunde–Nason 2011), статистика T_max, блочный бутстрап. Справочно.

    losses — дневные средние потери (даты × модели). Возвращает DataFrame (индекс — модель): p_mcs
    (модель в множестве уровня α, если p_mcs >= α) и порядок исключения (0 — первая исключена; лучшая — последняя).
    """
    names = list(losses.columns)
    X = losses.to_numpy(dtype=float)
    T = len(X)
    rng = np.random.default_rng(seed)
    idx = np.stack([_circ_idx(T, block, rng) for _ in range(n_boot)])  # (B, T)
    alive = list(range(len(names)))
    p_run, pmcs, order = 0.0, {}, {}
    step = 0
    while len(alive) > 1:
        D = X[:, alive] - X[:, alive].mean(axis=1, keepdims=True)  # d_i. по датам
        dbar = D.mean(axis=0)
        boot = D[idx].mean(axis=1)  # (B, m)
        se = boot.std(axis=0, ddof=1)
        t = dbar / se
        tmax_star = ((boot - dbar) / se).max(axis=1)
        p = float((tmax_star >= t.max()).mean())
        p_run = max(p_run, p)
        worst = int(np.argmax(t))
        pmcs[names[alive[worst]]], order[names[alive[worst]]] = p_run, step
        step += 1
        alive.pop(worst)
    pmcs[names[alive[0]]], order[names[alive[0]]] = 1.0, step
    return pd.DataFrame({"p_mcs": pmcs, "order": order}).loc[names]
