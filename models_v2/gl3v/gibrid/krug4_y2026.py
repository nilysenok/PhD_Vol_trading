"""Период по 03.02.2026 (К07): Г3 и Г4 на строках 05.01–03.02.2026 (панели `PANEL_R_Y2026_*`) с урезанным пулом.

Пул — ряды `PP.sostav(h)`, у которых есть значения во всех строках full (v_m17) и во всех строках 2026 года; XGBoost и опоры XGBoost в 2026 году нет, поэтому базовых
компонент две (HAR-J, LightGBM): основа A2 — равные веса двух в логарифмах. Веса правил и слои пересчитываются на истории только этих рядов (шаг вперёд, история — full,
строки 2026 года дописаны в конец ленты). Не продолжение Г3 один в один: рядом — Г3 на full с тем же урезанным пулом (цена урезания). Данные позже 27.02.2026 не читаются.
"""
from __future__ import annotations

from contextlib import contextmanager

import pandas as pd

from . import krug4_g4 as G, pravila_p as PP, smes

GOR = (1, 5, 22)
DVE_KOMPONENTY = (("harj", "lgbm"), ("f_harj", "f_lgbm"))  # (smes.KOMP, pravila_p.BAZA) без XGBoost


@contextmanager
def baza_bez_xgb():
    """В процессе: базовых компонент две (A2 и проверки пула считаются по ним); возврат старых значений при выходе."""
    old = (smes.KOMP, PP.BAZA)
    smes.KOMP, PP.BAZA = DVE_KOMPONENTY
    try:
        yield
    finally:
        smes.KOMP, PP.BAZA = old


def sostav_2026(h: int, full: pd.DataFrame, y26: pd.DataFrame) -> list:
    """Столбцы пула горизонта h, имеющиеся во всех строках full и 2026 года."""
    f = full[full["v_m17"]]
    return [c for c in PP.sostav(h) if f[c].notna().all() and y26[c].notna().all()]


def dannye_2026(h: int, full: pd.DataFrame, y26: pd.DataFrame):
    """Лента full (v_m17) + строки 2026 года; пул — `sostav_2026`."""
    cols = sostav_2026(h, full, y26)
    base = ["ticker", "date", "tp", "rv", *G.EXTRA]
    if (y26["date"] > pd.Timestamp("2026-02-27")).any() or (y26["tp"] > pd.Timestamp("2026-02-27")).any():
        raise ValueError("в панели 2026 года есть даты позже 27.02.2026")
    P = pd.concat([full[full["v_m17"]][base + cols], y26[y26["v_m17"]][base + cols]], ignore_index=True)
    return P.sort_values(["ticker", "date"]).reset_index(drop=True), cols


def schitat_2026() -> dict:
    """h → dict(P=панель вариантов на строках 2017 – 03.02.2026 с урезанным пулом, mesyacy, cols)."""
    dfs = {}
    for h in GOR:
        full = pd.read_parquet(G.PANEL_R / f"PANEL_R_full_h{h}.parquet")
        y26 = pd.read_parquet(G.PANEL_R / f"PANEL_R_Y2026_h{h}.parquet")
        dfs[h] = dannye_2026(h, full, y26)
    with baza_bez_xgb():
        return G.schitat_period(dfs)
