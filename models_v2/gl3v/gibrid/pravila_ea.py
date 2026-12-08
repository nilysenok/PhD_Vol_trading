"""Слои Эа и +Ар (Z12, карточка К11): арифметический ансамбль и два правила в уровнях.

Двенадцать правил = десять правил Э+ круга 7 (A2, P1, P2 ×4, P4 ×2, P3, P2с — `pravila_dv.pravila`, веса те же) и два новых: A1 — равные веса в уровнях по трём закрытым компонентам, P1а — равные веса в уровнях по всему пулу.
Ансамбль: геометрическое среднее правил (Э+ круга 7) или арифметическое (Эа, параметров нет); Э⁰ — тот же ансамбль по рядам без g² (для слоя ДК). Веса правил оцениваются только по прошлому (на дату d строки с `tp` ≤ d), новые правила весов не имеют.
"""
from __future__ import annotations

import numpy as np

from . import pravila_p as PP, pravila_p3 as P3, pravila_v as V


def srednee_arifm(F) -> np.ndarray:
    """Эа: арифметическое среднее прогнозов правил по столбцам (n, K) → (n,); прогноз ≤ 0 или нечисло — отказ (как у геометрического `pravila_v.ansambl`)."""
    F = np.asarray(F, float)
    if not (np.isfinite(F).all() and (F > 0).all()):
        raise ValueError("прогноз правила не число или ≤ 0")
    return F.mean(axis=1)


def dop_pravila(pul: PP.Pul) -> tuple:
    """A1 (равные веса в уровнях по трём закрытым компонентам пула) и P1а (то же по всему пулу) на строках `pul`."""
    return pul.df[list(PP.BAZA)].to_numpy(float).mean(axis=1), pul.X.mean(axis=1)


def ansambl(F10, F12, ea: int, ar: int) -> np.ndarray:
    """Итог ансамбля: правил десять (`ar` = 0) или двенадцать (`ar` = 1); среднее арифметическое (`ea` = 1) или геометрическое."""
    F = F12 if ar else F10
    return srednee_arifm(F) if ea else V.ansambl(F)


def pravila(dd, df, cols, nuzhen_e0: bool = True) -> dict:
    """Прогнозы правил на строках: F10, F12 по рядам `dd` (с g²), F10_0, F12_0 по рядам `df` (без g²; `nuzhen_e0` = False — совпадают с F10, F12). Порядок столбцов: `PP.IMENA` (8), P3, P2с, A1, P1а.

    Те же веса, что у `pravila_dv.pravila`: P2, P4, P3, P2с оцениваются по `dd` на строках с tp ≤ d; Э⁰ — их применение к рядам без g²."""
    pul = PP.Pul(dd, cols)
    it = pul.schitat()
    v3, v2s = P3.vesa_p3(pul), P3.vesa_p2s(pul)
    F10 = np.column_stack([it.F, P3.prognoz_p3(pul, v3), P3.prognoz_p2s(pul, v2s)])
    F12 = np.column_stack([F10, *dop_pravila(pul)])
    if not nuzhen_e0:
        return dict(F10=F10, F12=F12, F10_0=F10, F12_0=F12)
    p0 = PP.Pul(df, cols)
    F0 = [np.exp(p0.R.LF.mean(axis=1)), np.exp(p0.LX.mean(axis=1))] + [p0.prognoz(it.vesa[p], p.endswith("log") or p.startswith("P4")) for p in PP.IMENA[2:]]
    F10_0 = np.column_stack(F0 + [P3.prognoz_p3(p0, v3), P3.prognoz_p2s(p0, v2s)])
    return dict(F10=F10, F12=F12, F10_0=F10_0, F12_0=np.column_stack([F10_0, *dop_pravila(p0)]))


def ansambli(r: dict, ea: int, ar: int) -> tuple:
    """(Э, Э⁰) выбранного ансамбля по результату `pravila`."""
    return ansambl(r["F10"], r["F12"], ea, ar), ansambl(r["F10_0"], r["F12_0"], ea, ar)
