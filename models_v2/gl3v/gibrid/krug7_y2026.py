"""Период по 03.02.2026 (К10): Г7п (или Г6п, если ничего не принято) на строках 05.01–03.02.2026 (панели `PANEL_R7_Y2026_*`) с пулом из рядов, у которых есть значения во всех строках full и 2026 года.

В пуле 2026 года, в отличие от круга 4, есть XGBoost (`f_xgb`, `f_h1_xgb`, `f_h5_xgb` — готовые ячейки `period2/cells` копии XGBoost, `rasshir7`); опоры XGBoost в 2026 году нет (записка Г-002) — О в пуле 2026 года отсутствует, `f_xgb_opora*` и `f_st` вне пула.
Веса правил и слои пересчитываются на истории только этих рядов (шаг вперёд; история — full, строки 2026 года дописаны в конец ленты). Рядом — Г7п на full с тем же пулом (цена урезания). Данные позже 27.02.2026 не читаются.
"""
from __future__ import annotations

import pandas as pd

from . import krug3_g3 as K3, krug4_y2026 as Y4, krug7_g7 as G, krug7_tabl as T, pravila_p as PP

GRANICA = pd.Timestamp("2026-02-27")


def bez_o(imya: str) -> str:
    """Имя цепочки без слоя О (в 2026 году опоры нет): подмножество слоёв ДК, В4 из имени."""
    o, dk, v4 = T.SOSTAVY[imya]
    return next(k for k, v in T.SOSTAVY.items() if v == (0, dk, v4))


def dannye_2026(h: int, full: pd.DataFrame, y26: pd.DataFrame):
    """Лента full (v_m17) + строки 2026 года; пул — ряды `PP.sostav(h)` без пропусков в full и в 2026 году (базовые три обязаны быть)."""
    cols = Y4.sostav_2026(h, full, y26)
    if not set(PP.BAZA) <= set(cols):
        raise ValueError(f"h{h}: в пуле 2026 года нет базовой компоненты: {sorted(set(PP.BAZA) - set(cols))}")
    if (y26["date"] > GRANICA).any() or (y26["tp"] > GRANICA).any():
        raise ValueError("в панели 2026 года есть даты позже 27.02.2026")
    base = ["ticker", "date", "tp", "rv", *K3.EXTRA]
    P = pd.concat([full[full["v_m17"]][base + cols], y26[y26["v_m17"]][base + cols]], ignore_index=True)
    return P.sort_values(["ticker", "date"]).reset_index(drop=True), cols


def schitat_h(h: int, g7p: str) -> dict:
    """Варианты К10 на ленте 2017 – 03.02.2026 с пулом 2026 года: панель, пул; `imya` — имя цепочки, посчитанной для 2026 года (Г7п без О)."""
    full, y26 = G.pan7("full", h), G.pan7("Y2026", h)
    df, cols = dannye_2026(h, full, y26)
    r = G.schitat_h(h, df, cols, list(cols))
    return dict(P=G.panel(df, r), cols=cols, imya=bez_o(g7p), dk=r["dk"])
