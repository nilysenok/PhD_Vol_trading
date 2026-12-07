"""Т-009, Л41: данные круга 13 — дневные максимум, минимум и закрытие IMOEX для Supertrend индекса (`mxSTp`). Закрытие дня — как в `cel_dannye.read_imoex` (закрытие последней 10-минутной свечи дня),
максимум и минимум — экстремумы свечей дня. Ряд режется при чтении `begin < день после последнего дня режима` (разработка — ≤ 30.12.2021), затем проверяется охранником; режим `vorota` — только внутри `D.gate()`.
Ряд кладётся в `mk.ref["idx_hl"] = (даты, high, low, close)`; прежние поля рынка и поведение прежних точек не меняются."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402


def daily_hl(frame):
    """(даты, high, low, close) по свечам frame (столбцы begin, high, low, close): high — максимум, low — минимум, close — закрытие последней свечи дня."""
    b = pd.to_datetime(frame["begin"])
    f = frame.assign(date=b.dt.normalize(), b=b).sort_values("b")
    g = f.groupby("date")
    return (g["high"].max().index.values.astype("datetime64[D]"), g["high"].max().values.astype(float), g["low"].min().values.astype(float), g["close"].last().values.astype(float))


def read_imoex_hl(mode, path=D.IMOEX):
    """Дневные (даты, high, low, close) IMOEX режима `mode`: обрезка при чтении и охранник — как у `cel_dannye.read_imoex`."""
    last = D.last_day(mode)
    c = pd.read_parquet(path, columns=["begin", "high", "low", "close"], filters=D._cut_filter("begin", last, is_str=True))
    D._guard(pd.to_datetime(c["begin"]), last, "IMOEX (high, low)")
    return daily_hl(c)


def attach_idx_hl(mk, mode=None, path=D.IMOEX):
    """Положить `idx_hl` в `mk.ref` (если его нет); mode по умолчанию — режим рынка. Читает файл — режим `vorota` только внутри `D.gate()`."""
    if "idx_hl" not in mk.ref:
        mk.ref["idx_hl"] = read_imoex_hl(mk.mode if mode is None else mode, path)
    return mk.ref["idx_hl"]


def idx_flag_close(mk):
    """Закрытие дневного ряда `idx_hl` обязано совпасть с `mk.ref["idx"]` (те же даты и значения): иначе ошибка, не молчаливая подмена."""
    dates, _, _, close = mk.ref["idx_hl"]
    d0, c0 = mk.ref["idx"]
    if len(dates) != len(d0) or not (np.array_equal(dates, d0) and np.allclose(close, c0)):
        raise ValueError("idx_hl: даты или закрытия не совпадают с рядом IMOEX рынка")


if __name__ == "__main__":
    fr = pd.DataFrame({"begin": ["2020-01-06 10:00:00", "2020-01-06 18:30:00", "2020-01-07 10:00:00"], "high": [10.0, 12.0, 11.0], "low": [9.0, 8.0, 10.0], "close": [9.5, 11.0, 10.5]})
    d, h, l, c = daily_hl(fr)
    assert list(h) == [12.0, 11.0] and list(l) == [8.0, 10.0] and list(c) == [11.0, 10.5] and str(d[0]) == "2020-01-06"
    print("OK")
