"""Оценка М17 в двух чтениях периода (лист В25-CHTENIE). Обучений нет; QLIKE и М17 — только импорт `common` (второго определения нет).

Чтение А (каноническое): строка относится к году даты прогноза (full 2017–2025, dev 2017–2021, тест 2019: 2019).
Чтение Б: дополнительно дата цели не позже конца окна (full 31.12.2025, dev 31.12.2021; у теста 2019 — 31.12.2025, как в записке HAR-J: чтения равны).
Предел дат блока: дата прогноза и дата цели не позже 2026-02-03, иначе отказ до счёта.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import evalq, m17 as _m17

LIMIT = pd.Timestamp("2026-02-03")
READINGS = ("A", "B")
# окно: (годы даты прогноза, конец окна по дате цели для чтения Б)
WINDOWS = {
    "full": (tuple(range(2017, 2026)), pd.Timestamp("2025-12-31")),
    "dev": (tuple(range(2017, 2022)), pd.Timestamp("2021-12-31")),
    "t2019": ((2019,), pd.Timestamp("2025-12-31")),
}


class DateLimit(Exception):
    """Дата прогноза или дата цели позже 2026-02-03: счёт не начат."""


def check_dates(df: pd.DataFrame, tcol: str | None) -> None:
    """Отказ до счёта, если дата прогноза или цели (`tcol`) позже предела блока."""
    for c in ("date", tcol):
        if c and c in df.columns and len(df) and pd.to_datetime(df[c]).max() > LIMIT:
            raise DateLimit(f"{c}: {pd.to_datetime(df[c]).max().date()} позже {LIMIT.date()}")


def rows(df: pd.DataFrame, reading: str, window: str, tcol: str | None = "tp") -> pd.DataFrame:
    """Строки ряда с rv > 0, относящиеся к окну в данном чтении (до оценки; даты проверяются первыми)."""
    if reading not in READINGS:
        raise ValueError(f"чтение {reading!r}: допустимы A | B")
    if window not in WINDOWS:
        raise ValueError(f"окно {window!r}: допустимы {sorted(WINDOWS)}")
    check_dates(df, tcol)
    years, end = WINDOWS[window]
    d = df[df["rv"] > 0]
    d = d[pd.to_datetime(d["date"]).dt.year.isin(years)]
    if reading == "B":
        d = d[pd.to_datetime(d[tcol]) <= end]
    return d


def m17(ряд: pd.DataFrame, чтение: str, окно: str, tcol: str | None = "tp", fcols: tuple = ("f",)) -> dict:
    """М17 ряда (date, ticker, rv, f[, tcol]) в чтении А или Б в окне full | dev | t2019.

    tcol — столбец даты цели (h1, h5: `tp`; h22: `tpan` — сессия панели t⁺, как `tp` HAR-J; `tcal` — календарная, на 7,7 % строк другая).
    fcols — столбцы прогноза; больше одного (зёрна) — потеря строки = среднее потерь зёрен (как `t2019.calc.losses`).
    Возврат: {m17, n (строк), n_tickers}. Бумаг не 17 — отказ `m17.M17Refusal`.
    """
    d = rows(ряд, чтение, окно, tcol).copy()
    f = np.column_stack([d[c].to_numpy(float) for c in fcols])
    if not (np.isfinite(f).all() and (f > 0).all()):
        raise evalq.KeyMismatch("прогноз не конечен или <= 0")
    d["a"] = np.mean([evalq.qlike(d["rv"].to_numpy(float), f[:, i]) for i in range(f.shape[1])], axis=0)
    d["date"] = pd.to_datetime(d["date"])
    d["year"] = d["date"].dt.year
    T = _m17.per_ticker(d, ["a"], WINDOWS[окно][0])
    return {"m17": float(_m17.m17(T)["a"]), "n": int(len(d)), "n_tickers": int(len(T))}
