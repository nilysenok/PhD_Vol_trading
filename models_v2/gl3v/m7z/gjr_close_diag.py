"""Диагностические строки GJR (Ж-312 Р1-B), объясняющие печатное 0,501 / 0,567 / 0,601. Это не прогнозы вперёд и не кандидаты.

`print` — «как печатано» (`moex_volatility/scripts/garch_10min_v2b.py`): свечи `moex_discovery`, основная сессия 10:00–18:40, ночной разрыв оставлен,
GJR(1,1,1) normal по умолчанию `arch`, флаг сходимости не проверяется; прогноз дня t = Σσ² баров дня t (одинаков по h). Шаг Y — подгонка по барам <= 31.12.(Y−1);
для Y = 2019 это ровно печатная постановка.
`noirao` — то же, но бар |r| > 20 000 б.п. (IRAO 2015-01-20) исключён из выборки подгонки; фильтр идёт по неизменным данным. Если в обучающей части шага
такого бара нет, подгонка совпадает с `print` и берётся её результат.
"""
from __future__ import annotations

import warnings
from datetime import time as dtime

import numpy as np
import pandas as pd

from ..m7 import gjr, spec

CANDLES = spec.ROOT / "moex_discovery/data/final_v6/candles_10m/stocks"
SCALE2 = gjr.SCALE ** 2


def load(tk: str) -> pd.DataFrame:
    """Свечи основной сессии (10:00–18:40) до отсечки full: date, r (б.п., без обнуления артефакта)."""
    d = pd.read_parquet(CANDLES / f"{tk}.parquet", columns=["timestamp", "close"])
    t = d["timestamp"].dt.time
    d = d[(t >= dtime(10, 0)) & (t <= dtime(18, 40)) & (d["timestamp"] < spec.CUTS["full"] + pd.Timedelta(days=1))].reset_index(drop=True)
    d["date"] = d["timestamp"].dt.normalize()
    d["r"] = np.log(d["close"] / d["close"].shift(1)) * gjr.SCALE
    return d.dropna(subset=["r"]).reset_index(drop=True)


def _sum_day(d: pd.DataFrame, tk: str, Y: int, r_fit: np.ndarray) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = gjr._model(r_fit).fit(disp="off").params  # как печатано: умолчания arch, флаг не смотрим
    sub = d[d["date"] <= pd.Timestamp(Y, 12, 31)]
    s2 = pd.Series(gjr.filtered_s2(sub["r"].to_numpy(), p)).groupby(sub["date"].to_numpy()).sum() / SCALE2
    s2 = s2[s2.index.year == Y]
    return pd.DataFrame({"date": s2.index, "ticker": tk, "step": Y, "f": s2.to_numpy()})


def step_pair(d: pd.DataFrame, tk: str, Y: int):
    """(print, noirao, есть_артефакт_в_обучении) для шага Y: два DataFrame (date, ticker, step, f)."""
    fit = d.loc[d["date"] <= pd.Timestamp(Y - 1, 12, 31), "r"].to_numpy()
    a = _sum_day(d, tk, Y, fit)
    bad = np.abs(fit) > gjr.ARTEFACT
    if not bad.any():
        return a, a, False
    return a, _sum_day(d, tk, Y, fit[~bad]), True
