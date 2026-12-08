"""Слой Кр (Z16, карточка К14): односторонняя подтяжка прогноза горизонта h к прогнозам более коротких горизонтов той же даты, шагом вперёд.

ln F* = ln F + κ·max(0, ln S − ln F − b); F — ансамбль без слагаемого g² (Э⁰), S — геометрическое среднее столбцов пула `f_h{k}_*`, k < h (прогнозы коротких горизонтов на ту же дату d: строка, ключ (ticker, date)),
b на дату d — среднее (ln S − ln F) по всем строкам всех бумаг с датой ≤ d (равный вес строки, включая дату d). На h1 столбцов нет — слой пуст.
κ — общая, сетка 0…1 шаг 0,05; на первый торговый день месяца — минимум среднего QLIKE ряда Э* (Э с g² × то же отношение) по известным строкам (`tp` ≤ d₀), `pravila_m.ocenit_po_mesyacam`; до 126 известных дат κ = 0.
Ансамбль с g² (Э) умножается на отношение Э⁰*/Э⁰: слагаемое g² не трогается. Контроль: ln S циклически сдвинут на 250 строк внутри каждой бумаги, b пересчитан по сдвинутому ряду, κ — настоящая.
"""
from __future__ import annotations

import re

import numpy as np

from . import pravila_l as PL, pravila_m as PM

KAPPA = np.round(np.arange(0.0, 1.0 + 1e-9, 0.05), 2)
MIN_DAT, SDVIG_KONTROL = PL.MIN_DAT, PL.SDVIG_KONTROL
_IMYA = re.compile(r"f_h(\d+)_.+")


def koroche(k: int, h: int) -> bool:
    """Ряд горизонта k входит в S для горизонта h (мутация (г) — k ≤ h: ряд своего или более длинного горизонта)."""
    return k < h


def stolbcy_s(cols, h: int) -> list:
    """Столбцы пула с именами `f_h{k}_*`, k < h (порядок пула)."""
    return [c for c in cols if (m := _IMYA.fullmatch(c)) and koroche(int(m.group(1)), h)]


def ln_s(df, cols, h: int):
    """ln S по строкам df — среднее ln столбцов `stolbcy_s` (прогнозы той же строки); нет столбцов — None (слой пуст)."""
    s = stolbcy_s(cols, h)
    if not s:
        return None
    X = df[s].to_numpy(float)
    if not (np.isfinite(X).all() and (X > 0).all()):
        raise ValueError("ряды S должны быть конечными и > 0")
    return np.log(X).mean(axis=1)


def nakopitelnoe_srednee(x, dj, T) -> np.ndarray:
    """Среднее x по всем строкам с датой ≤ даты строки (расширяющееся, равный вес строки), по строкам; dj — номер даты календаря (мутация (б) — среднее по всей выборке)."""
    x = np.asarray(x, float)
    return (np.cumsum(np.bincount(dj, x, T)) / np.cumsum(np.bincount(dj, minlength=T)))[dj]


def b_proshloe(x, dj, T) -> np.ndarray:
    """b на дату строки: расширяющееся среднее x = ln S − ln F по строкам всех бумаг с датой ≤ d."""
    return nakopitelnoe_srednee(x, dj, T)


def odnostoronnyaya(u) -> np.ndarray:
    """Подтяжка только вверх: max(0, ·) (мутация (в) — тождественная, двусторонняя)."""
    return np.maximum(0.0, u)


def vhod_sloya(E, E0) -> np.ndarray:
    """Ряд, к которому применяется слой: ансамбль без g² (Э⁰); слагаемое g² слоем не трогается (мутация (е) — ансамбль с g²)."""
    return E0


def sdvig_po_bumagam(x, tid, k: int) -> np.ndarray:
    """Циклический сдвиг ряда на k строк внутри каждой бумаги (строки идут по бумаге и дате)."""
    x, tid = np.asarray(x, float), np.asarray(tid)
    out = np.empty_like(x)
    for t in np.unique(tid):
        m = tid == t
        out[m] = np.roll(x[m], k)
    return out


def sloj_kr(date, tp, rv, tid, E, E0, lnS, sdvig: int = 0, kappa=None) -> dict:
    """Слой Кр на строках (по бумаге и дате): Э*, Э⁰*, κ по датам календаря (`kappa`) и по строкам (`kappa_row`), z = max(0, ln S − ln F − b), таблица месяцев.
    `lnS` — None: слой пуст (Э, Э⁰ без изменений, κ = 0). `sdvig` > 0 — контроль (ln S сдвинут по бумагам); `kappa` — готовая κ по датам календаря (контроль берёт настоящую)."""
    E, E0, tid = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    if lnS is None:
        return dict(E=E, E0=E0, kappa=np.zeros(len(D)), kappa_row=np.zeros(len(E)), z=np.zeros(len(E)), tab=None)
    lnE0, s = np.log(vhod_sloya(E, E0)), np.asarray(lnS, float)
    if sdvig:
        s = sdvig_po_bumagam(s, tid, sdvig)
    x = s - lnE0
    z = odnostoronnyaya(x - b_proshloe(x, dj, len(D)))
    tab = None
    if kappa is None:
        r = PM.ocenit_po_mesyacam(date, tp, rv, E, lnE0, lnE0[:, None] + KAPPA[None, :] * z[:, None], KAPPA)
        kappa, tab = r["param"], r["tab"]
    kappa = np.asarray(kappa, float)
    ln0 = lnE0 + kappa[dj] * z
    return dict(E=E * np.exp(ln0 - lnE0), E0=np.exp(ln0), kappa=kappa, kappa_row=kappa[dj], z=z, tab=tab)
