"""Правило якорей опоры (Т68). Все маски — по датам строки t и датам цели tp; только прошлое якоря.

- дата прогноза ≥ 01.01.2017: годовой якорь базовой, D = 01.01.Y; обучение — пары с датой от D − (12 + 62) месяцев до 31.12.(Y − 2), цель раньше D;
- дата 01.10.2015 … 31.12.2016: «ранний» якорь = начало квартала; обучение — все пары с целью раньше начала квартала (`rannij = 1`);
- раньше 01.10.2015: опоры нет;
- прогон теста 2019: одна оценка по парам с датой 2014–2017 и целью ≤ 31.12.2017 (`harj_pod`: маска якоря 2019 плюс два условия).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .har import SPEC, Spec

GOD_FROM = 2017  # первый год годового якоря
EARLY_FROM = pd.Timestamp("2015-10-01")  # первый ранний якорь
T19_TRAIN_START = pd.Timestamp("2014-01-01")
T19_TRAIN_END = pd.Timestamp("2017-12-31")
T19_ANCHOR = pd.Timestamp("2018-01-01")  # метка оценки теста 2019: первый день, которого она не видит
T19_ROWS = (2018, 2019)  # строки, которые оценка теста 2019 оценивает


def anchor_of(dates) -> tuple:
    """(якорь, kind) по датам строк: kind 'god' | 'rannij' | '' (опоры нет); якорь — NaT, если опоры нет."""
    d = pd.Series(pd.to_datetime(dates))
    god = d.dt.year >= GOD_FROM
    early = (~god) & (d >= EARLY_FROM)
    anchor = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    anchor[god] = pd.to_datetime(d[god].dt.year.astype(str) + "-01-01")
    anchor[early] = d[early].dt.to_period("Q").dt.start_time
    kind = np.where(god, "god", np.where(early, "rannij", ""))
    return anchor.to_numpy(), kind


def train_mask(kind: str, anchor: pd.Timestamp, date, tp, base, spec: Spec = SPEC) -> np.ndarray:
    """Строки обучения оценки якоря `anchor` (до исключения дефектных пар — они уже в `base`)."""
    if kind == "god":
        lo = anchor - pd.DateOffset(months=12 + spec.window_months)
        hi = pd.Timestamp(anchor.year - spec.train_end_lag, 12, 31)
        return base & (date >= np.datetime64(lo)) & (date <= np.datetime64(hi))  # цель раньше D следует из даты (≤ 22 строк); проверяет pit
    if kind == "rannij":
        end = anchor + pd.DateOffset(months=3) if spec.early_tp_inside else anchor
        return base & (tp < np.datetime64(end))
    raise ValueError(f"kind {kind!r}")


def t19_mask(date, tp, base, spec: Spec = SPEC) -> np.ndarray:
    """Обучение прогона теста 2019: дата в [01.01.2014, 31.12.2017], цель ≤ 31.12.2017, окно якоря 2019 (с 01.11.2012 — не связывает)."""
    m = train_mask("god", pd.Timestamp(2019, 1, 1), date, tp, base, spec)
    return m & (date >= np.datetime64(T19_TRAIN_START)) & (tp <= np.datetime64(T19_TRAIN_END))
