"""Пятая форма прогноза «Т2в» (карточка, запись 04.12.2026 18:03): exp(ŷ + s²_в/2), s²_в (бумага, h, якорь Y) — дисперсия (ddof = 1) вневыборочных
остатков ln(RV) − ŷ валидационных лет якорей 2017…Y этой бумаги (`st6_ostatki`, `st6_pick.s2_pooled`).

Прежние модули не меняются: `enable()` в ЭТОМ процессе делает список форм пятиэлементным (exp, T2a, T2b, T2p, T2v) во всех модулях, где он импортирован,
и оборачивает `ocenka.read_stage` (добавляет столбец s2_v по (бумага, год даты прогноза = якорь), знает ступень и h) и `ocenka.form_frames` (форма T2v).
Остатки ступени неполны — read_stage возвращает None («не готова»), как для неготовых ячеек. Включение — только в командах st6_*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import st3_forms, st6_ostatki
from .consts import CELLS, EPS

FORMS5 = ("exp", "T2a", "T2b", "T2p", "T2v")


def enable() -> None:
    from . import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy
    st3_forms.enable()
    for m in (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy):
        m.FORMS = FORMS5
    if getattr(ocenka.read_stage, "_st6", False):
        return
    read0, frames0 = ocenka.read_stage, ocenka.form_frames

    def read_stage(stage, h, years, tmax, root=CELLS, strict=True):
        """strict=False: нет остатков Т2в — строки без s2_v (форма T2v не строится), а не «ступень не готова»."""
        rows = read0(stage, h, years, tmax, root)
        if rows is None or "T2v" not in ocenka.FORMS:
            return rows
        try:
            s2 = st6_ostatki.s2v_map(stage, h, [int(y) for y in years], root)
        except FileNotFoundError as e:
            if not strict:
                return rows
            print(f"{stage} h{h}: остатки Т2в не готовы ({e}), пропуск")
            return None
        rows = rows.copy()
        rows["s2_v"] = [s2[(t, d.year)] for t, d in zip(rows["ticker"], rows["date"])]
        return rows

    def form_frames(rows):
        out = frames0(rows)
        if "T2v" in ocenka.FORMS and "s2_v" in rows:
            f = np.clip(np.exp(rows["yhat"] + rows["s2_v"] / 2), EPS, None)
            out["T2v"] = pd.DataFrame({"date": rows["date"], "ticker": rows["ticker"], "rv": rows["rv"], "f": f})
        return out

    read_stage._st6 = form_frames._st6 = True
    ocenka.read_stage, ocenka.form_frames = read_stage, form_frames
