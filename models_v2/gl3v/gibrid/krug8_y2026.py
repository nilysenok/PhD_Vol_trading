"""Период по 03.02.2026 (К11): варианты круга 8 (Г7п, Эа, +Ар, Л, Г8, Л2, контроль Л) на строках 05.01–03.02.2026 (панели `PANEL_R7_Y2026_*`) с пулом из рядов, у которых есть значения во всех строках full и 2026 года (как в круге 7, без О).

Веса правил и слои пересчитываются на истории только этих рядов (шаг вперёд; история — full, строки 2026 года дописаны в конец ленты). Все варианты считаются сразу; Г8п выбирается по правилу принятия на full и тесте 2019 (до 2026 года), поэтому от 2026 года не зависит.
Данные позже 27.02.2026 не читаются.
"""
from __future__ import annotations

import pandas as pd

from . import krug3_g3 as K3, krug4_y2026 as Y4, krug8_g8 as G, pravila_p as PP

GRANICA = pd.Timestamp("2026-02-27")


def dannye_2026(h: int, full: pd.DataFrame, y26: pd.DataFrame):
    """Лента full (v_m17) + строки 2026 года; пул — `Y4.sostav_2026` (базовые три обязаны быть); признаки Д, выходных и `s_rynok_otkl`."""
    cols = Y4.sostav_2026(h, full, y26)
    if not set(PP.BAZA) <= set(cols):
        raise ValueError(f"h{h}: в пуле 2026 года нет базовой компоненты: {sorted(set(PP.BAZA) - set(cols))}")
    if (y26["date"] > GRANICA).any() or (y26["tp"] > GRANICA).any():
        raise ValueError("в панели 2026 года есть даты позже 27.02.2026")
    base = ["ticker", "date", "tp", "rv", *K3.EXTRA, "s_rynok_otkl"]
    P = pd.concat([full[full["v_m17"]][base + cols], y26[y26["v_m17"]][base + cols]], ignore_index=True)
    return P.sort_values(["ticker", "date"]).reset_index(drop=True), cols


def schitat_h(h: int) -> dict:
    """Все варианты К11 на ленте 2017 – 03.02.2026 с пулом 2026 года: панель и пул."""
    full, y26 = G.pan7("full", h), G.pan7("Y2026", h)
    df, cols = dannye_2026(h, full, y26)
    return dict(P=G.panel(df, G.schitat_h(h, df, cols)), cols=cols)
