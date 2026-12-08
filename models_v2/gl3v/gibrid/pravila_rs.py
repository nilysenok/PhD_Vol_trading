"""Слой Рс (Z16, карточка К14): расхождение трёх закрытых компонент как признак режима, шагом вперёд.

s² строки — дисперсия (ddof = 0) ln прогнозов HAR-J, XGBoost, LightGBM этой бумаги на дату d (известна на d без задержки); s̄² на дату d — среднее s² по всем строкам всех бумаг с датой ≤ d (равный вес строки, включая d).
Множитель exp(γ·(s² − s̄²)) умножает ансамбль без слагаемого g² (Э⁰); Э — на то же отношение, слагаемое g² не трогается. γ — общая, сетка 0…3 шаг 0,25; на первый торговый день месяца — минимум среднего QLIKE
ряда Э* по известным строкам (`tp` ≤ d₀, `pravila_m.ocenit_po_mesyacam`) того ряда, на который слой ложится (в цепочке — выход Кр); до 126 известных дат γ = 0.
Контроль: ряд s² циклически сдвинут на 250 строк внутри каждой бумаги, s̄² пересчитан по сдвинутому ряду, γ — настоящая.
"""
from __future__ import annotations

import numpy as np

from . import pravila_kr as PK, pravila_l as PL, pravila_m as PM, pravila_p as PP

GAMMA = np.round(np.arange(0.0, 3.0 + 1e-9, 0.25), 2)
MIN_DAT, SDVIG_KONTROL = PL.MIN_DAT, PL.SDVIG_KONTROL


def s2_ryada(df) -> np.ndarray:
    """s² по строкам: дисперсия (ddof = 0) ln `f_harj`, `f_lgbm`, `f_xgb` строки (пул до g²)."""
    X = df[list(PP.BAZA)].to_numpy(float)
    if not (np.isfinite(X).all() and (X > 0).all()):
        raise ValueError("три закрытые компоненты должны быть конечными и > 0")
    return np.var(np.log(X), axis=1)


def s2_proshloe(s2, dj, T) -> np.ndarray:
    """s̄² на дату строки: расширяющееся среднее s² по строкам всех бумаг с датой ≤ d (мутация (б) — `pravila_kr.nakopitelnoe_srednee` по всей выборке)."""
    return PK.nakopitelnoe_srednee(s2, dj, T)


def vhod_sloya(E, E0) -> np.ndarray:
    """Ряд, к которому применяется слой: Э⁰; g² слоем не трогается (мутация (е) — ансамбль с g²)."""
    return E0


def sloj_rs(date, tp, rv, tid, E, E0, s2, sdvig: int = 0, gamma=None) -> dict:
    """Слой Рс на строках (по бумаге и дате): Э*, Э⁰*, γ по датам календаря (`gamma`) и по строкам (`gamma_row`), u = s² − s̄², таблица месяцев. `sdvig` > 0 — контроль; `gamma` — готовая γ по датам."""
    E, E0, tid, s2 = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid), np.asarray(s2, float)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    if sdvig:
        s2 = PK.sdvig_po_bumagam(s2, tid, sdvig)
    u = s2 - s2_proshloe(s2, dj, len(D))
    lnE0, tab = np.log(vhod_sloya(E, E0)), None
    if gamma is None:
        r = PM.ocenit_po_mesyacam(date, tp, rv, E, lnE0, lnE0[:, None] + GAMMA[None, :] * u[:, None], GAMMA)
        gamma, tab = r["param"], r["tab"]
    gamma = np.asarray(gamma, float)
    ln0 = lnE0 + gamma[dj] * u
    return dict(E=E * np.exp(ln0 - lnE0), E0=np.exp(ln0), gamma=gamma, gamma_row=gamma[dj], u=u, tab=tab)
