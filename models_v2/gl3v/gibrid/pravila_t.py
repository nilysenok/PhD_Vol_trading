"""Слой Т (Z15, карточка К13): сглаживание прогноза во времени, по бумаге шагом вперёд.

ln F*_t = (1 − μ)·ln F_t + μ·ln F*_{t−1} по строкам бумаги в порядке дат прогноза (первая строка бумаги — без изменений); F — ансамбль без слагаемого g² (Э⁰, в цепочке — после М).
Э (с g² на строках гэпа) умножается на отношение Э⁰*/Э⁰: слагаемое g² не сглаживается. μ — общая, сетка 0…0,9 шаг 0,05; на первый торговый день месяца — минимум среднего QLIKE по известным строкам (`pravila_m.ocenit_po_mesyacam`),
кандидат μ′ — ряд с постоянным μ′ с начала истории (рекурсия смотрит только назад); до 126 известных дат μ = 0. Контроль: предыдущее значение берётся у следующей бумаги по кругу, μ — настоящая.
"""
from __future__ import annotations

import numpy as np

from . import pravila_l as PL, pravila_m as PM

MU = np.round(np.arange(0.0, 0.9 + 1e-9, 0.05), 2)


def predyduschee(X, s, t, perm=None) -> np.ndarray:
    """Что стоит в сглаживании на месте ln F*_{t−1}: состояние s (K, бумаги) своей бумаги, в контроле — бумаги perm[i] (мутация (в) — прогноз следующей даты X[t + 1])."""
    return s if perm is None else s[:, perm]


def rekursiya(X, MUS, perm=None) -> np.ndarray:
    """Сглаженные ряды: X (T, бумаги) — ln F по датам календаря (NaN — бумаги нет на дату), MUS (T, K) — μ по датам для K вариантов; результат (T, K, бумаги).
    Бумага без предыдущего значения берёт ln F как есть; на даты, где бумаги нет, состояние сохраняется."""
    T, nt = X.shape
    K = MUS.shape[1]
    out, s = np.full((T, K, nt), np.nan), np.full((K, nt), np.nan)
    for t in range(T):
        x, mu = X[t][None, :], MUS[t][:, None]
        p = predyduschee(X, s, t, perm)
        new = np.where(np.isfinite(p), (1.0 - mu) * x + mu * p, x)
        s = np.where(np.isfinite(x), new, s)
        out[t] = np.where(np.isfinite(x), s, np.nan)
    return out


def sloj_t(date, tp, rv, tid, E, E0, perm=None, mu=None) -> dict:
    """Слой Т на строках (по бумаге и дате): Э*, Э⁰*, μ по датам календаря (`mu`) и по строкам (`mu_row`), таблица месяцев. `perm` — контроль (кодам бумаг сопоставлена другая бумага); `mu` — готовая μ по датам."""
    E, E0, tid = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    T, nt, lnE0 = len(D), int(tid.max()) + 1, np.log(PM.vhod_sloya(E, E0))
    X = np.full((T, nt), np.nan)
    X[dj, tid] = lnE0
    tab = None
    if mu is None:
        kand = rekursiya(X, np.tile(MU, (T, 1)))[dj, :, tid]
        r = PM.ocenit_po_mesyacam(date, tp, rv, E, lnE0, kand, MU)
        mu, tab = r["param"], r["tab"]
    mu = np.asarray(mu, float)
    ln0 = rekursiya(X, mu[:, None], perm)[dj, 0, tid]
    return dict(E=E * np.exp(ln0 - lnE0), E0=np.exp(ln0), mu=mu, mu_row=mu[dj], tab=tab)
