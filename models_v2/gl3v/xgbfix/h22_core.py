"""Лист H22 (X-003, `docs/plany/xgb/PRAVILA.md` §2): показатели устойчивости М17 ряда h22 по таблице потерь.

Вход — таблица потерь `L` (date, ticker, rv, year, a) из `common.m17_table._own_L` (a — среднее ПОТЕРЬ зёрен, КЛ0).
Одно определение метрики (Д7): М17 — `common.m17`, D1 — `common.evalq`; здесь только срезы (без бумаги, без года).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import evalq, m17

GOAL = 1.100  # цель М17 full h22; границы включительно (≤)
YEARS = tuple(range(2017, 2026))
N_T = m17.N_TICKERS


def q_ticker(L: pd.DataFrame, years=YEARS) -> pd.Series:
    """Средняя потеря каждой бумаги за годы `years` (индекс — бумага); бумаг не ровно 17 (в т.ч. пустая лента) — M17Refusal, как у `m17.m17`."""
    q = m17.per_ticker(L, ["a"], years)["a"]
    if len(q) != N_T:
        raise m17.M17Refusal(f"бумаг {len(q)} из {N_T}: срезы М17 не считаются")
    return q


def m17_of(L: pd.DataFrame, years=YEARS) -> float:
    """М17 окна: среднее по 17 бумагам от средней потери бумаги (`common.m17`; не 17 бумаг — отказ)."""
    return float(m17.m17(m17.per_ticker(L, ["a"], years))["a"])


def d1_of(L: pd.DataFrame, years=YEARS) -> float:
    """D1: среднее годовых значений (внутри года — пул строк), `common.evalq.d1`."""
    return float(evalq.d1(L, ["a"], years)["a"])


def subset_m17(q: pd.Series, exclude=()) -> float:
    """Явная формула «М17 без бумаг»: среднее средних потерь оставшихся бумаг. exclude = () — на 17 бумагах совпадает с `m17.m17` (сверка в таблицах)."""
    left = q.drop(list(exclude))  # неизвестная бумага — KeyError
    return float(left.mean())


def loto(L: pd.DataFrame, years=YEARS) -> pd.DataFrame:
    """П2: М17 без каждой бумаги по очереди (среднее остальных 16); столбцы q, m_without, ok (≤ GOAL)."""
    q = q_ticker(L, years)
    w = pd.Series({t: subset_m17(q, (t,)) for t in q.index})
    return pd.DataFrame({"q": q, "m_without": w, "ok": w <= GOAL})


def loto_summary(t: pd.DataFrame) -> dict:
    """Минимум и максимум «без бумаги» с именами и число значений ≤ цели."""
    return {"min": float(t["m_without"].min()), "min_ticker": str(t["m_without"].idxmin()), "max": float(t["m_without"].max()),
            "max_ticker": str(t["m_without"].idxmax()), "n_ok": int(t["ok"].sum()), "n": len(t)}


def tickers_table(L: pd.DataFrame, years=YEARS) -> pd.DataFrame:
    """П6: средняя потеря бумаги, ранг (1 — наибольшая потеря), вклад в М17 = q/17 и доля вклада."""
    q = q_ticker(L, years)
    n = L[L["year"].isin(list(years))].groupby("ticker").size()
    out = pd.DataFrame({"q": q, "n_rows": n, "rank_desc": q.rank(ascending=False, method="min").astype(int), "contrib": q / len(q)})
    out["share"] = out["contrib"] / out["contrib"].sum()
    return out.sort_values("rank_desc")


def years_table(L: pd.DataFrame, years=YEARS) -> pd.DataFrame:
    """П3: по годам — пул (слагаемое D1), М17 года, доли в сумме потерь строк, в сумме годовых пулов и в сумме годовых М17."""
    sub = L[L["year"].isin(list(years))]
    ys = sorted(sub["year"].unique())
    pooled = evalq.by_year(sub, ["a"])["a"].loc[ys]
    m17y = m17.m17_by_year(sub, ["a"], ys)[0]["a"].loc[ys]
    rows = sub.groupby("year")["a"].sum().loc[ys]
    return pd.DataFrame({"n_rows": sub.groupby("year").size().loc[ys], "pooled": pooled, "m17_year": m17y, "share_rows": rows / rows.sum(),
                         "share_pooled": pooled / pooled.sum(), "share_m17": m17y / m17y.sum()})


def without_year(L: pd.DataFrame, years=YEARS) -> pd.DataFrame:
    """П3: М17 и D1 на оставшихся годах без каждого года по очереди (при 9 годах — 8 лет в каждой строке)."""
    rows = {}
    for y in years:
        rest = [x for x in years if x != y]
        rows[y] = {"m17_without": m17_of(L, rest), "d1_without": d1_of(L, rest)}
    return pd.DataFrame(rows).T
