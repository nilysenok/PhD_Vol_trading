"""HARJ-ITOG2: метрики. Одно определение М17 — функции проекта; здесь только выбор строк и сводки образца `harj_itog.it_metr` (по бумагам, по годам, без года, без бумаги) — импорт, не копия."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_itog import it_metr as IM

from . import i2_spec as S


def loss_table(fr: pd.DataFrame, window: str = "full", years=None) -> pd.DataFrame:
    return IM.loss_table(fr, window, years)


def m17(fr: pd.DataFrame, window: str = "full", years=None) -> float:
    """М17 окна (dev | full, по году даты прогноза) или явных лет (тест 2019 — [2019], валидация — [2018])."""
    return IM.m17_of(fr, window, years)


def per_ticker(fr: pd.DataFrame, window: str = "full", years=None) -> pd.Series:
    return IM.per_ticker(fr, window, years)


def without_year(L: pd.DataFrame) -> dict:
    """{год: М17 full без года}."""
    return IM.without_year(L, S.YEARS)


def without_ticker(L: pd.DataFrame) -> dict:
    """{бумага: среднее QLIKE остальных 16 бумаг}."""
    return IM.without_ticker(L, S.YEARS)


def year_rows(fr: pd.DataFrame, h: int) -> pd.DataFrame:
    """По годам 2017–2025: М17 года (по бумагам) и пул года (таблица 3.2), цель таблицы 3.2; итоги — в `attrs`."""
    return IM.year_rows(fr, h)
