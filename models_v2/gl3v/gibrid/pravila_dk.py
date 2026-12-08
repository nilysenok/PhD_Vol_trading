"""Слой ДК (Z10, карточка К10): коэффициент c дивидендного слагаемого. F = m·Э⁰ + c·g² на строках гэпа вместо m·Э⁰ + g² (m — множитель выходных сессий, 1 вне ячеек; Э⁰ — ансамбль без g², как в слое ДВ).

c оценивается по прошлому: на первый торговый день каждого месяца d₀ берутся известные строки гэпа (`tp` ≤ d₀, `smes.chislo_izvestnyh`; g² > 0), все бумаги, свой горизонт; ĉ — минимум Σ QLIKE(rv, F⁰ + c·g²) по c ∈ [0, C_MAX],
F⁰ = m·Э⁰ — прогноз основы без слагаемого (веса строк равные); c = 1 + n/(n + 30)·(ĉ − 1), n — число известных строк гэпа; пока их меньше 20, c = 1. Месяц строки — месяц её даты прогноза; c меняется раз в месяц.
Контроль: те же g² приписаны строкам со сдвигом цели на 3 торговых дня от гэпа (`kontrol_stroki`) — ĉ там обязан быть близок к 0 (слагаемое не нужно там, где гэпа нет).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from . import smes as S

MIN_STROK, K_STYAG, C_MAX, SHAG = 20, 30, 20.0, 0.01
SDVIG_KONTROL = 3  # торговых дней цели от гэпа
PORIG_KONTROL = 0.25  # ĉ контроля ≤ порога — «близок к 0» (карточка не задаёт число: умолчание отступления)


def qlike_summa(c, F0, g2, rv) -> float:
    f = F0 + c * g2
    return float(np.sum(rv / f + np.log(f)))


def ocenka_c(F0, g2, rv) -> float:
    """ĉ: минимум суммы QLIKE по c ∈ [0, C_MAX] (сетка 0,01, затем уточнение на соседнем отрезке)."""
    F0, g2, rv = (np.asarray(x, float) for x in (F0, g2, rv))
    if not len(rv):
        return float("nan")
    cs = np.arange(0.0, C_MAX + SHAG / 2, SHAG)
    f = F0[None, :] + cs[:, None] * g2[None, :]
    v = (rv[None, :] / f + np.log(f)).sum(axis=1)
    j = int(np.argmin(v))
    lo, hi = cs[max(j - 1, 0)], cs[min(j + 1, len(cs) - 1)]
    r = minimize_scalar(lambda c: qlike_summa(c, F0, g2, rv), bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10))
    return float(r.x) if r.fun <= v[j] else float(cs[j])


def styanut(c_hat: float, n: int) -> float:
    """c = 1 + n/(n + 30)·(ĉ − 1); меньше MIN_STROK известных строк — 1."""
    return 1.0 if n < MIN_STROK else 1.0 + n / (n + K_STYAG) * (c_hat - 1.0)


def nachalo_mesyaca(date) -> np.ndarray:
    """Первая дата ленты в месяце каждой строки (по датам прогноза всех строк): d₀ строки."""
    d = pd.Series(pd.DatetimeIndex(np.asarray(date, "datetime64[ns]")))
    u = pd.Series(np.sort(d.unique()))
    m0 = u.groupby(u.dt.year * 100 + u.dt.month).transform("min")
    return m0.to_numpy("datetime64[ns]")[np.searchsorted(u.to_numpy(), d.to_numpy())]


def koefficienty(date, tp, F0, g2, rv, strok) -> dict:
    """c на строку (n,) и таблица месяцев (d₀, n, ĉ, c). `strok` — строки, несущие слагаемое (гэп или строки контроля); оценка — только по ним, известным на d₀."""
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    F0, g2, rv = (np.asarray(x, float) for x in (F0, g2, rv))
    ok = np.asarray(strok, bool) & (g2 > 0)
    if not (np.isfinite(F0[ok]).all() and (F0[ok] > 0).all() and np.isfinite(rv[ok]).all() and (rv[ok] > 0).all()):
        raise ValueError("на строках гэпа Э⁰ и rv должны быть конечными и > 0")
    i = np.flatnonzero(ok)
    o = i[np.argsort(tp[i], kind="stable")]
    d0 = nachalo_mesyaca(date)
    mes = np.unique(d0)
    n = S.chislo_izvestnyh(tp[o], mes)  # известные на d₀ строки: tp ≤ d₀
    rows, c_m = [], np.ones(len(mes))
    for q, d in enumerate(mes):
        j = o[: n[q]]
        ch = ocenka_c(F0[j], g2[j], rv[j]) if n[q] else float("nan")
        c_m[q] = styanut(ch, int(n[q]))
        rows.append(dict(d0=pd.Timestamp(d), n_izvestnyh=int(n[q]), c_hat=ch, c=c_m[q]))
    return dict(c=c_m[np.searchsorted(mes, d0)], mesyacy=pd.DataFrame(rows))


def formula(m, E0, g2, c) -> np.ndarray:
    """F = m·Э⁰ + c·g² (мутация «c ко всему прогнозу» — подмена на c·(m·Э⁰ + g²))."""
    return np.asarray(m, float) * np.asarray(E0, float) + np.asarray(c, float) * np.asarray(g2, float)


def primenit(m, E, E0, g2, gap, c) -> np.ndarray:
    """Прогноз слоя: на строках гэпа m·Э⁰ + c·g², на прочих m·Э (Э — ансамбль по рядам с g²)."""
    m, E = np.asarray(m, float), np.asarray(E, float)
    return np.where(np.asarray(gap, float) == 1, formula(m, E0, g2, c), m * E)


def kontrol_stroki(ticker, tp, gap, g2) -> tuple:
    """Контроль: g² строки гэпа (бумага i, цель G) приписано строке той же бумаги с целью на 3 торговых дня позже (календарь целей — все `tp` ленты); строки, сами несущие гэп, не берутся.
    Возвращает (g2 контроля, маска строк контроля)."""
    ticker, tp, gap, g2 = np.asarray(ticker), np.asarray(tp, "datetime64[ns]"), np.asarray(gap, float), np.asarray(g2, float)
    kal = np.unique(tp)
    pos = {(t, d): k for k, (t, d) in enumerate(zip(ticker, tp))}
    gk, mk = np.zeros(len(tp)), np.zeros(len(tp), bool)
    for i in np.flatnonzero((gap == 1) & (g2 > 0)):
        j = int(np.searchsorted(kal, tp[i])) + SDVIG_KONTROL
        k = pos.get((ticker[i], kal[j])) if j < len(kal) else None
        if k is not None and gap[k] != 1:
            gk[k], mk[k] = g2[i], True
    return gk, mk
