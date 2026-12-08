"""Слой Ог (Z24, карточка К17): хвостовая огибающая короткого горизонта (h5, h22; на h1 пуст).

S и b — как в слое Кр круга 11 (`pravila_kr`): S — геометрическое среднее столбцов пула `f_h{k}_*`, k < h той же даты d; b на дату строки — расширяющееся среднее ln S − ln F по строкам всех бумаг с датой ≤ d (включая d); F — Э⁰ (ансамбль без g²).
x = ln S − ln F − b; τ — хвостовой порог x (`hvost.porog`: квантиль 95 % x строк с датой строго раньше d). Если x > τ: ln F* = ln F + (x − τ), иначе прогноз не меняется; обучаемых коэффициентов нет; до 252 известных дат слой не действует.
Ансамбль с g² (Э) умножается на отношение Э⁰*/Э⁰: слагаемое g² не трогается. Контроль: ln S сдвинут на 250 строк внутри каждой бумаги (циклически), b и τ пересчитаны по сдвинутому ряду.
Мутации — функции-крючки: `poroga_og` ((б) — порога нет: подтяжка при любом x > 0), `vhod_og` ((е) — ансамбль с g²); граница прошлого квантиля — `hvost.konec_proshlogo`.
"""
from __future__ import annotations

import numpy as np

from . import hvost as HV, pravila_kr as PK, pravila_l as PL, pravila_m as PM

SDVIG_KONTROL = PK.SDVIG_KONTROL


def vhod_og(E, E0) -> np.ndarray:
    """Ряд, к которому применяется слой: ансамбль без g² (Э⁰); слагаемое g² не трогается (мутация (е) — ансамбль с g²)."""
    return E0


def poroga_og(dj, x, T) -> np.ndarray:
    """Хвостовой порог по датам календаря (мутация (б) — нулевой: подтяжка при любом x > 0)."""
    return HV.porog(dj, x, T)


def sloj_og(date, tp, rv, tid, E, E0, lnS, sdvig: int = 0) -> dict:
    """Слой Ог на строках (по бумаге и дате): Э*, Э⁰*, x, τ, добавка dln = max(0, x − τ) там, где слой действует, маска срабатывания `srab`. `lnS` — None: слой пуст (без изменений). `sdvig` > 0 — контроль."""
    E, E0, tid = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, nk = PL.kalendar(date, tp)
    n = len(E)
    if lnS is None:
        return dict(E=E, E0=E0, x=np.full(n, np.nan), tau=np.full(n, np.nan), dln=np.zeros(n), srab=np.zeros(n, bool))
    V = vhod_og(E, E0)
    lnV, s = np.log(V), np.asarray(lnS, float)
    if sdvig:
        s = PK.sdvig_po_bumagam(s, tid, sdvig)
    r = s - lnV
    x = r - PK.b_proshloe(r, dj, len(D))
    tau = poroga_og(dj, x, len(D))[dj]
    dln = np.where(HV.dejstvuet(nk)[dj], HV.prevyshenie(x, tau), 0.0)
    return dict(E=E * np.exp(dln), E0=V * np.exp(dln), x=x, tau=tau, dln=dln, srab=dln > 0)
