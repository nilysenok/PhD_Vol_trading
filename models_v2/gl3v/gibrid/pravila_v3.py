"""Слой В3 (Z09, карточка К09): ячейки сессий выходного дня по дню недели.

Ячейка слоя В2 (`pravila_v.nomer_yacheyki`: 1 — (1,0), 2 — (0,1), 3 — (1,1)) дополняется днём недели цели для выходных целей (`vyh_tp` = 1: суббота или воскресенье)
и днём недели даты прогноза для выходных дат прогноза (`vyh_d` = 1). Код ячейки: номер·100 + (день недели даты + 1, если `vyh_d` = 1)·10 + (день недели цели + 1, если `vyh_tp` = 1);
строка (0,0) — код 0, множитель 1. Каждая новая ячейка оценивается и стягивается как в В2: общий множитель n/(n + 30), множитель бумаги — к общему n_б/(n_б + 30) (`pravila_v2.mnozhiteli_bumag`).
Строки `iskl` (ДВ) в оценку не входят (`pravila_dv.tp_ocenki`), но множитель для них считается. `podyach` = False — слой В2 без дополнения (с тем же исключением).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_dv as DV, pravila_v as V, pravila_v2 as V2


def den_celi(date, tp) -> np.ndarray:
    """День недели даты цели (пн = 0 … вс = 6); мутация «по дате прогноза» — подмена этой функции."""
    return pd.DatetimeIndex(np.asarray(tp, "datetime64[ns]")).dayofweek.to_numpy()


def den_daty(date, tp) -> np.ndarray:
    """День недели даты прогноза (пн = 0 … вс = 6)."""
    return pd.DatetimeIndex(np.asarray(date, "datetime64[ns]")).dayofweek.to_numpy()


def kod_yachejki(date, tp, vyh_d, vyh_tp) -> np.ndarray:
    """Код ячейки В3 строки: номер ячейки В2 · 100 + день недели даты прогноза (для выходных дат) · 10 + день недели цели (для выходных целей); (0,0) — 0."""
    yach = V.nomer_yacheyki(vyh_d, vyh_tp)
    sd = np.where(np.asarray(vyh_d, float) == 1, den_daty(date, tp) + 1, 0)
    st = np.where(np.asarray(vyh_tp, float) == 1, den_celi(date, tp) + 1, 0)
    return np.where(yach > 0, yach * 100 + sd * 10 + st, 0)


def mnozhiteli_v3(ti, date, tp, rv, f, vyh_d, vyh_tp, iskl=None, podyach: bool = True, k: float = V.K_STYAG, kb: float = V2.K_STYAG_B) -> dict:
    """Множители: m (бумаги, на строку), nb (известных строк бумаги в ячейке), m_ob (общий множитель ячейки), kod (код ячейки); вне ячеек 1, 0, 1, 0."""
    rv, f = np.asarray(rv, float), np.asarray(f, float)
    if not (np.isfinite(rv).all() and (rv > 0).all() and np.isfinite(f).all() and (f > 0).all()):
        raise ValueError("rv и f должны быть конечными и > 0")
    yach = V.nomer_yacheyki(vyh_d, vyh_tp)
    kod = kod_yachejki(date, tp, vyh_d, vyh_tp) if podyach else yach
    tp_o = DV.tp_ocenki(tp, iskl)
    if not podyach:
        m, nb, mo = V2.mnozhiteli_bumag(ti, date, tp_o, rv, f, yach, k, kb)
        return dict(m=m, nb=nb, m_ob=mo, kod=kod)
    m, nb, mo = np.ones(len(rv)), np.zeros(len(rv), int), np.ones(len(rv))
    for c in np.unique(kod[kod > 0]):
        msk = kod == c
        mc, nc, oc = V2.mnozhiteli_bumag(ti, date, tp_o, rv, f, msk.astype(int), k, kb)
        m[msk], nb[msk], mo[msk] = mc[msk], nc[msk], oc[msk]
    return dict(m=m, nb=nb, m_ob=mo, kod=kod)
