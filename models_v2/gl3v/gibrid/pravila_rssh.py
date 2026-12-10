"""Круг 22 (Z49, карточка К25): слой Рс-ш — расхождение компонент (слой Рс, `pravila_rs`, круг 11) только при общерыночном хвосте самой величины расхождения. Тонкая обёртка: логика Рс не копируется.

Величина расхождения — s² строки (`pravila_rs.s2_ryada`: дисперсия ln прогнозов HAR-J, XGBoost, LightGBM; как у слоя Рх К18). Хвостовой порог τ — `hvost.porog` (квантиль 95 % s² строк с датой строго раньше d, слой действует с 252 известных дат). Широта Шˢ(d) — доля строк даты d (бумаг, имеющих строку на d), у которых s² > τ;
условие Шˢ ≥ `SH.POROG` (0,5, нестрого). γ — оценка исходного слоя Рс (минимум QLIKE по прошлым известным строкам, без условия); условие меняет только применение: на датах с Шˢ < 0,5 γ = 0 (множитель 1, прогноз не меняется).
Контроль: s² сдвинут на 250 строк внутри бумаги в u = s² − s̄², в τ и в широте; γ — настоящая. На датах с условием слой — исходный Рс побитно (при пороге 0 — на всех датах); на остальных датах Э и Э⁰ возвращаются без пересчёта (побитно).
"""
from __future__ import annotations

import numpy as np

from . import hvost as HV, pravila_kr as PK, pravila_l as PL, pravila_rs as PS, pravila_shir as SH

SDVIG_KONTROL = PS.SDVIG_KONTROL


def shirina_s2(date, tp, tid, s2, sdvig: int = 0) -> tuple:
    """(Шˢ по датам календаря (T,), флаг хвоста s² по строкам, τ по строкам); `sdvig` > 0 — ряд s² сдвинут по бумагам."""
    D, dj, nk = PL.kalendar(date, tp)
    s = PK.sdvig_po_bumagam(s2, tid, sdvig) if sdvig else np.asarray(s2, float)
    tau = HV.porog(dj, s, len(D))[dj]
    flag = HV.dejstvuet(nk)[dj] & (HV.prevyshenie(s, tau) > 0)
    return SH.shirina(flag, dj, np.asarray(tid), len(D)), flag, tau


def sloj_rssh(date, tp, rv, tid, E, E0, s2, gamma, sdvig: int = 0) -> dict:
    """Рс-ш на строках (по бумаге и дате): Э*, Э⁰*, γ по строкам после условия (`gamma_row`), u = s² − s̄², широта по датам и по строкам (`shirina`, `shirina_row`), флаг хвоста s² (`srab_s2`), τ.
    `gamma` — γ исходного слоя по датам календаря (`PS.sloj_rs(...)["gamma"]`; в контроле — настоящая)."""
    tid = np.asarray(tid)
    sh, flag, tau = shirina_s2(date, tp, tid, s2, sdvig)
    D, dj, _ = PL.kalendar(date, tp)
    g = np.where(sh >= SH.POROG, np.asarray(gamma, float), 0.0)
    L = PS.sloj_rs(date, tp, rv, tid, E, E0, s2, sdvig, g)
    usl = (sh >= SH.POROG)[dj]  # строки дат с условием: там слой — исходный Рс; на остальных датах Э и Э⁰ возвращаются как есть (Э⁰ без пересчёта через логарифм)
    return dict(E=L["E"], E0=np.where(usl, L["E0"], np.asarray(E0, float)), gamma_row=L["gamma_row"], u=L["u"], shirina=sh, shirina_row=sh[dj], srab_s2=flag, tau=tau)
