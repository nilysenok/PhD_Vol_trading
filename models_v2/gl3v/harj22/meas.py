"""Измерения М1–М6 карточки и годовые значения в двух усреднениях. Чистые функции над кадром потерь `L` (date, ticker, year, a).

Одно определение М17 на всё (`common.m17`, Д7). Два усреднения по годам — разные величины, не смешиваются:
- «по бумагам»: за год — среднее по 17 бумагам от средней потери бумаги за год (`m17.m17_by_year`, m17.py:37-48);
- «по годам, как в таблице 3.2»: за год — пул строк года (`evalq.by_year`, evalq.py:66-68), итог — простое среднее годовых
  (D1: `evalq.d1`, evalq.py:71-74; в таблице 3.2 R14 итог — `tab3/tabs_full.py:32` через `tab3/metr.py:81-83`).
"""
from __future__ import annotations

import pandas as pd

from ..common import evalq, m17, m17_extra
from . import spec


def m17_of(L: pd.DataFrame, years) -> float:
    return float(m17.m17(m17.per_ticker(L, ["a"], list(years)))["a"])


def tickers_q(L: pd.DataFrame, years=spec.YEARS) -> pd.Series:
    """М1: q_i — QLIKE бумаги i за окно (17 значений, индекс — бумага)."""
    return m17.per_ticker(L, ["a"], list(years))["a"]


def loto(q: pd.Series) -> pd.Series:
    """М3: М17 без бумаги i = (Σq − q_i)/(n − 1) для каждой i (делитель 16 при 17 бумагах)."""
    s = float(q.sum())
    return pd.Series({t: (s - float(x)) / (len(q) - 1) for t, x in q.items()})


def without_year(L: pd.DataFrame, years=spec.YEARS) -> pd.Series:
    """М4: М17 по строкам остальных лет (бумага → среднее по её строкам оставшихся лет → среднее по 17), индекс — исключённый год."""
    return pd.Series({y: m17_of(L, [x for x in years if x != y]) for y in years})


def crisis_cuts(L: pd.DataFrame, years=spec.YEARS) -> dict:
    """М4: срезы `m17.CRISES` (целые календарные годы: без 2020, без 2022, только 2020, только 2022); «только» — справка, с целью не сравнивается."""
    out = {}
    for label, mode, y in m17.CRISES:
        ys = [x for x in years if (x != y if mode == "drop" else x == y)]
        out[label] = m17_of(L, ys)
    return out


def yearly(L: pd.DataFrame, years=spec.YEARS) -> pd.DataFrame:
    """Годовые значения: pooled (пул строк года, как таблица 3.2), m17y (по бумагам), число строк и бумаг года."""
    by = evalq.by_year(L, ["a"])["a"]
    yr, ny = m17.m17_by_year(L, ["a"], list(years))
    sub = L[L["year"].isin(list(years))]
    return pd.DataFrame({"pooled": by.loc[list(years)], "m17y": yr["a"].loc[list(years)], "n_rows": sub.groupby("year").size().loc[list(years)],
                         "n_tickers": ny.loc[list(years)]})


def yearly_totals(L: pd.DataFrame, years=spec.YEARS) -> dict:
    """Итоги двух усреднений: D1 (среднее годовых pooled), среднее годовых М17_y, М17 full (бумага → все годы); последнее ≠ среднему годовых."""
    y = yearly(L, years)
    return {"d1": float(evalq.d1(L, ["a"], list(years))["a"]), "mean_pooled": float(y["pooled"].mean()), "mean_m17y": float(y["m17y"].mean()),
            "m17_full": m17_of(L, years)}


def weights(L: pd.DataFrame, years=spec.YEARS) -> pd.DataFrame:
    """Три итога и веса лет. Пул всех строк: вес года w_y = доля его строк, итог P = Σ w_y·пул_y. М17 full — бумага → все годы: вес года у бумаги — доля её строк.
    Вклад года в М17 full — точный: c_y = среднее по бумагам от (Σ потерь бумаги в году y) / (число строк бумаги); Σ c_y = М17 full.
    Порог «цель теряется при исключении года»: пул года p_y < GOAL + (P − GOAL)/w_y (алгебра пула строк; сверяется с `without_year` в тесте)."""
    s = L[L["year"].isin(list(years))]
    n_i = s.groupby("ticker").size()
    c = s.groupby(["ticker", "year"])["a"].sum().unstack().div(n_i, axis=0).mean().loc[list(years)]
    n = s.groupby("year").size().loc[list(years)]
    w = n / len(s)
    pool = float(s["a"].mean())
    p_y = s.groupby("year")["a"].mean().loc[list(years)]
    return pd.DataFrame({"w": w, "contrib": c, "contrib_share": c / c.sum(), "dmean": (1.0 / len(w) - w) * p_y, "thr": spec.GOAL + (pool - spec.GOAL) / w}).assign(pool_all=pool)


def windows(L: pd.DataFrame, wins=spec.WINDOWS5) -> list:
    """М5: М17 в окнах подряд идущих лет (список окон объявлен до счёта, spec.WINDOWS5)."""
    return [{"from": a, "to": b, "len": b - a + 1, "m17": m17_of(L, range(a, b + 1))} for a, b in wins]


def extra(L: pd.DataFrame) -> dict:
    """М6 (справка): М17 2022–2025; без сессий выходного дня (толкование (8); `m17_extra.extra_cols`), число исключённых строк."""
    ex = m17_extra.extra_cols(L, spec.YEARS)
    return {"m17_2022_2025": m17_of(L, range(2022, 2026)), "m17_no_weekend": float(ex["M17_no_weekend"]), "n_weekend": int(ex["n_weekend"])}


def lose(v: float) -> bool:
    """«Цель теряется» — строго М17 > GOAL (м7: значение ровно 0,900 цель не теряет)."""
    return bool(v > spec.GOAL)
