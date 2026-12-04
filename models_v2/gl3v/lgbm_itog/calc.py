"""Свёртки QLIKE версии по годам и бумагам (лист В1-ITOG). Формула QLIKE и М17 — `common.evalq`, `common.m17` (Д7: своих нет).

Вход — таблица потерь `L` из `common.evalq.align` со столбцами date, ticker, rv, year (год ДАТЫ прогноза), a (потеря версии).
Две годовые величины (не смешивать):
  вид (а) — М17 года: QLIKE каждой бумаги за год, затем среднее по 17 бумагам;
  вид (б) — пул строк года: среднее потерь всех строк года.
Три свёртки итога 2017–2025:
  М17 — QLIKE бумаги за весь период, среднее по 17 бумагам (метрика цели);
  по годам (а) / (б) — простое среднее девяти годовых чисел вида (а) / (б) (вид (б) = D1 диссертации);
  по строкам — среднее потерь всех строк периода (= D2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import evalq, m17

YEARS = tuple(range(2017, 2026))


def year_m17(L: pd.DataFrame, y: int) -> float:
    """Вид (а): М17 одного года (отказ `M17Refusal`, если бумаг в году не 17)."""
    return float(m17.m17(m17.per_ticker(L, ["a"], [y]))["a"])


def year_pool(L: pd.DataFrame, y: int) -> float:
    """Вид (б): среднее потерь всех строк года."""
    return float(L.loc[L["year"] == y, "a"].mean())


def m17_period(L: pd.DataFrame, years=YEARS) -> float:
    """М17 периода: QLIKE бумаги за все строки лет `years`, затем среднее по бумагам."""
    return float(m17.m17(m17.per_ticker(L, ["a"], list(years)))["a"])


def mean_of_years_a(L: pd.DataFrame, years=YEARS) -> float:
    """По годам, вид (а): простое среднее годовых М17."""
    return float(np.mean([year_m17(L, y) for y in years]))


def mean_of_years_b(L: pd.DataFrame, years=YEARS) -> float:
    """По годам, вид (б): простое среднее годовых пулов (= `evalq.d1`)."""
    return float(np.mean([year_pool(L, y) for y in years]))


def mean_of_rows(L: pd.DataFrame, years=YEARS) -> float:
    """По строкам: среднее потерь всех строк периода (= `evalq.d2`)."""
    return float(L.loc[L["year"].isin(list(years)), "a"].mean())


def summary(L: pd.DataFrame, years=YEARS) -> dict:
    """Три свёртки итога (четыре числа: по годам — в двух видах)."""
    return {"m17": m17_period(L, years), "years_a": mean_of_years_a(L, years), "years_b": mean_of_years_b(L, years),
            "rows": mean_of_rows(L, years)}


def yearly(L: pd.DataFrame, years=YEARS) -> pd.DataFrame:
    """Таблица по годам: вид (а), вид (б), строк, бумаг, дат. Год без данных — NaN."""
    out = []
    for y in years:
        sub = L[L["year"] == y]
        out.append({"year": y, "view_a": year_m17(L, y) if len(sub) else float("nan"), "view_b": year_pool(L, y) if len(sub) else float("nan"),
                    "n_rows": int(len(sub)), "n_tickers": int(sub["ticker"].nunique()), "n_dates": int(sub["date"].nunique())})
    return pd.DataFrame(out)


def year_pair(L: pd.DataFrame, y: int) -> dict:
    """Один год (2019): вид (а), вид (б), строк, бумаг; оценка строго на строках года `y` по дате."""
    sub = L[L["year"] == y]
    if sub.empty:
        raise ValueError(f"нет строк года {y}")
    return {"view_a": year_m17(L, y), "view_b": year_pool(L, y), "n_rows": int(len(sub)), "n_tickers": int(sub["ticker"].nunique())}


def check_vs_evalq(L: pd.DataFrame, years=YEARS) -> float:
    """Макс. |расхождение| наших видов (б) и «по строкам» с `evalq.d1` / `evalq.d2` (общая формула диссертации)."""
    s = summary(L, years)
    return max(abs(s["years_b"] - float(evalq.d1(L, ["a"], years)["a"])), abs(s["rows"] - float(evalq.d2(L, ["a"], years)["a"])))
