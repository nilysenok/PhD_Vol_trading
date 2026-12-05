"""Ряд общей модели для Т19о: ln F по (бумага, дата прогноза) — среднее арифметическое ln F зёрен (= ln среднего геометрического F зёрен).

Источник — `xgbfix.spec_series.current(h)` (h5 — LAD.XG5.XL6.К1, h22 — UPR8.XG22.L6; кадры по зёрнам date, ticker, rv, f — в том виде, как их читает сводка общей модели:
h5 с калибровкой К1 по закрытым парам, h22 без калибровки). Модель не меняется. Строка есть только если она есть у ВСЕХ зёрен (иначе зёрна не сопоставимы — строки нет).
Чистая функция `geo_mean` — для тестов. Читаются только строки по дате прогноза ≤ 31.12.2025 (`stat.series.read_frame`).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .consts import EPS


def geo_mean(frames: list) -> pd.DataFrame:
    """Кадры зёрен (date, ticker, f) -> (date, ticker, lnf): lnf = среднее ln f по зёрнам; в строках без полного набора зёрен или с f ≤ 0 / nan — строки нет."""
    if not frames:
        raise ValueError("нет зёрен")
    parts = []
    for i, fr in enumerate(frames):
        d = fr[["date", "ticker", "f"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        if d.duplicated(["ticker", "date"]).any():
            raise ValueError(f"зерно {i}: повторы (бумага, дата)")
        d[f"l{i}"] = np.where(d["f"] > 0, np.log(np.clip(d["f"].to_numpy(dtype=float), EPS, None)), np.nan)
        parts.append(d.drop(columns="f").set_index(["ticker", "date"]))
    both = pd.concat(parts, axis=1, join="inner")
    both = both.dropna()
    out = both.mean(axis=1).rename("lnf").reset_index()
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def load(h: int) -> pd.DataFrame:
    """Ряд общей модели горизонта h: (ticker, date, lnf) для всех дат 2017–2025 (оценка dev режет по дате цели в самой ячейке)."""
    from models_v2.gl3v.xgbfix import spec_series
    return geo_mean(spec_series.current(h))


def digest(g: pd.DataFrame) -> str:
    """Сводка ряда для ключа кэша: sha256 по строкам (бумага, дата, ln F) — подмена любого значения даёт другой ключ."""
    x = g.sort_values(["ticker", "date"])
    hh = hashlib.sha256()
    hh.update(pd.util.hash_pandas_object(x[["ticker", "date"]], index=False).to_numpy().tobytes())
    hh.update(np.ascontiguousarray(x["lnf"].to_numpy(dtype=float)).tobytes())
    return hh.hexdigest()
