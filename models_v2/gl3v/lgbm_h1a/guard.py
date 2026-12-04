"""Лист В2-H1A: границы dev и запретные пути. Только dev: шаги 2017–2021, t⁺ ≤ 2021-12-31, бары begin < 2021-12-31 (последний день 2021-12-30).

Отказ (исключение) до обработки, а не фильтр после: бары ≥ 2026-03-02, файлы `fwd`/`OTL`/`.full.` не читаются никогда.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением (--data-root)
DEV_END = pd.Timestamp("2021-12-31")  # t⁺ и даты строк не позже
BAR_CUT = pd.Timestamp("2021-12-31")  # бары: begin < BAR_CUT, т.е. дни ≤ 2021-12-30
FWD_FROM = pd.Timestamp("2026-03-02")  # отложенная выборка: не читать никогда
YEARS = tuple(range(2017, 2022))
FORBIDDEN = ("fwd", "OTL", "PROTOKOL_OTLOZH", ".full.", "_full_")


class DevError(RuntimeError):
    """Нарушена граница dev или запретный путь."""


def guard_path(p) -> Path:
    s = str(p)
    hit = [k for k in FORBIDDEN if k in s]
    if hit:
        raise DevError(f"запрещённый путь {s}: {hit}")
    return Path(p)


def check_years(years) -> tuple:
    years = tuple(years)
    if not years or any(y not in YEARS for y in years):
        raise DevError(f"шаги вне 2017–2021: {years}")
    return years


def check_bars(b: pd.DataFrame, cut: pd.Timestamp = BAR_CUT) -> pd.DataFrame:
    """Бары строго до `cut` (≤ BAR_CUT); пустой набор или бар позже границы — отказ."""
    if cut > BAR_CUT:
        raise DevError(f"граница баров {cut.date()} позже {BAR_CUT.date()}")
    if len(b) == 0 or b["begin"].max() >= cut:
        raise DevError(f"бары ≥ {cut.date()} или пусто")
    return b


def check_dates(df: pd.DataFrame, cols=("date",)) -> None:
    for c in cols:
        if df[c].max() > DEV_END:
            raise DevError(f"{c}: {df[c].max().date()} > {DEV_END.date()}")
