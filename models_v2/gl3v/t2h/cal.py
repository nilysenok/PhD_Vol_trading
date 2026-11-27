"""Р3-T2H: калибровка уровня КЛ1–КЛ4 к сохранённым рядам T2 (множитель — `kal.pit.factor`, только он; пакет `kal` не правится).

Кадр: date, ticker, rv, f (формат `upr.series.load`); t⁺ берётся из панели full. Параметр дня d зависит от пар с t⁺ ≤ d (PIT, протокол KAL).
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.kal import pit

_TP: dict = {}


def tp_of(h: int) -> pd.DataFrame:
    """Ключи (date, ticker) панели full и дата цели t⁺ (tp{h})."""
    if h not in _TP:
        p = data.load("full")[["date", "ticker", f"tp{h}"]].rename(columns={f"tp{h}": "tp"})
        _TP[h] = p
    return _TP[h]


def with_tp(df: pd.DataFrame, h: int) -> pd.DataFrame:
    m = df.merge(tp_of(h), on=["date", "ticker"], how="left", validate="one_to_one")
    if m["tp"].isna().any():
        raise ValueError(f"h={h}: у {int(m['tp'].isna().sum())} строк нет t⁺")
    return m


def calibrate(frames: list, h: int, variant: str) -> list:
    """Кадры (по зёрнам) с f·c; каждое зерно калибруется своими закрытыми парами."""
    out = []
    for d in frames:
        m = with_tp(d, h)
        k = pit.factor(m, variant)
        out.append(m.assign(f=m["f"].to_numpy(float) * k)[["date", "ticker", "rv", "f"]])
    return out
