"""Проверки листа Р5-GRU: PIT множителя КЛ1 на усечённых данных, мутант «пул с будущим», воспроизведение KAL_OSN."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import load, tables

STEP = 25  # каждая 25-я дата (для всех бумаг ряда)
LEAD = 31  # календарных дней ≈ 22 сессии вперёд — мутант


def pit_check(df: pd.DataFrame, model: str, lead_days: int = 0) -> dict:
    """Множитель КЛ1 дня d на кадре, усечённом до пар t⁺ ≤ d (+ строки самой даты d как запрос), против множителя полного кадра.

    Честный расчёт: расхождение ровно 0; при lead_days > 0 (пул с будущим) — отлично от 0."""
    full = load.kl1(df, model, lead_days)
    dates = np.sort(df["date"].unique())[300::STEP]
    worst, nrow = 0.0, 0
    for d in dates:
        cut = df[(df["tp"] <= d) | (df["date"] == d)].reset_index(drop=True)
        c = load.kl1(cut, model, lead_days)
        a = c[(cut["date"] == d).to_numpy()]
        b = full[(df["date"] == d).to_numpy()]
        worst = max(worst, float(np.max(np.abs(a - b))))
        nrow += len(a)
    return {"n_dates": len(dates), "n_rows": nrow, "max_abs_diff": worst}


def reproduce(V: dict) -> list:
    """Сверка М17 без калибровки (все 5 рядов) и с КЛ1 (GRU, LSTM) с `KAL/KAL_OSN.csv`: (имя, моё, KAL, |разность|)."""
    K = pd.read_csv(load.KAL_OSN)
    K = K[K["h"] == load.H].set_index("model")
    out = []
    for m in ("GRU", "LSTM", "LGB", "HARJ", "XGB"):
        for w, c0, c1 in (("dev", "M17_dev_KL0", "M17_dev"), ("full", "M17_full_KL0", "M17_full")):
            k = load.KAL_NAME[m]
            mine = tables.m17(V[(m, "raw")], w)
            out.append((f"{m} {w} raw", mine, float(K.loc[k, c0]), abs(mine - float(K.loc[k, c0]))))
            if m in ("GRU", "LSTM"):
                mine = tables.m17(V[(m, "KL1")], w)
                out.append((f"{m} {w} KL1", mine, float(K.loc[k, c1]), abs(mine - float(K.loc[k, c1]))))
    return out
