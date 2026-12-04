"""HARJ-ITOG: метрики. Одно определение М17 — функции проекта (`harj_h1.metr`, `common.m17`, `common.evalq`); здесь только выбор строк и сводки (по бумагам, по годам, без года, без бумаги)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.harj_h1 import metr

from . import it_spec as S


def loss_table(fr: pd.DataFrame, window: str = "full", years=None) -> pd.DataFrame:
    """Таблица потерь окна `window` (по году даты прогноза; dev — цель ≤ 31.12.2021) или явных лет `years`; строки rv ≤ 0 исключает `align`."""
    if years is None:
        return metr.losses({"a": fr}, window)
    d = fr.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"].dt.year.isin(list(years))].reset_index(drop=True)
    return evalq.align({"a": d[["date", "ticker", "rv", "f"]]})


def m17_of(fr: pd.DataFrame, window: str = "full", years=None) -> float:
    L = loss_table(fr, window, years)
    ys = list(years) if years is not None else list(metr.YEARS[window])
    return float(m17.m17(m17.per_ticker(L, ["a"], ys))["a"])


def per_ticker(fr: pd.DataFrame, window: str = "full", years=None) -> pd.Series:
    L = loss_table(fr, window, years)
    ys = list(years) if years is not None else list(metr.YEARS[window])
    return m17.per_ticker(L, ["a"], ys)["a"]


def without_year(L: pd.DataFrame, years=S.YEARS) -> dict:
    """М17 окна без каждого из годов: {год: М17}; остальные годы — пул строк бумаги, как у М17 окна."""
    return {y: float(m17.m17(m17.per_ticker(L, ["a"], [x for x in years if x != y]))["a"]) for y in years}


def without_ticker(L: pd.DataFrame, years=S.YEARS) -> dict:
    """М17 окна без каждой бумаги: {бумага: среднее QLIKE остальных 16 бумаг} (отказ `m17` при числе бумаг ≠ 17 здесь сознательно обходится: исключение — смысл строки)."""
    T = m17.per_ticker(L, ["a"], list(years))["a"]
    if len(T) != m17.N_TICKERS:
        raise m17.M17Refusal(f"бумаг {len(T)} из {m17.N_TICKERS}")
    return {t: float(T.drop(t).mean()) for t in T.index}


def exits(values: dict, h: int) -> int:
    """Число случаев выхода из коридора ±5 % цели full в словаре «исключение → М17»."""
    return int(sum(not S.in_corridor(v, h) for v in values.values()))


def year_rows(fr: pd.DataFrame, h: int, window: str = "full") -> pd.DataFrame:
    """Две колонки по годам окна: М17 года (по бумагам) и пул строк года (таблица 3.2), рядом цель диссертации; итоговые числа — в `attrs`."""
    t = metr.by_year_tables(fr, window)
    ys = list(metr.YEARS[window])
    df = pd.DataFrame({"год": ys, "по_бумагам_М17_года": [t["M17_year"].get(y, np.nan) for y in ys], "по_годам_пул_года": [t["pooled_year"].loc[y] for y in ys]})
    goal = dict(zip(S.YEARS, S.YEAR_GOAL[h]))
    df["цель_табл_3.2"] = [goal.get(y, np.nan) for y in ys]
    df.attrs.update(M17_window=t["M17_window"], mean_of_years=t["M17_mean_of_years"], D1=t["D1"])
    return df
