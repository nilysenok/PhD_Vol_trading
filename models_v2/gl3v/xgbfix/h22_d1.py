"""Лист H22, П9 (дополнение 04.12 (круг 2), записано после счёта, на вердикт по правилам не влияет): цель 1,100 в единицах D1.

D1 — среднее годовых пул-значений (`common.evalq.d1`), цель 1,100 выведена в этих единицах (печатное D1 исходной спецификации 1,127). Здесь срезы D1 рядом с М17:
без каждой бумаги, без каждого года, и D1* выборки бутстрапа (пул строк года по выбранным датам с кратностью; год без строк в выборке не входит в среднее — как у `evalq.d1`,
которое усредняет годы, присутствующие в таблице). Определения метрик — `h22_core` (одно определение, Д7).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import h22_core as C


def d1_loto(L: pd.DataFrame, years=C.YEARS) -> pd.DataFrame:
    """D1 и М17 без каждой бумаги по очереди (индекс — бумага): D1 — пересчёт на строках оставшихся 16 бумаг (годовой пул, среднее по годам), М17 — среднее остальных 16."""
    q = C.q_ticker(L, years)
    rows = {t: {"m17_without": C.subset_m17(q, (t,)), "d1_without": C.d1_of(L[L["ticker"] != t], years)} for t in q.index}
    return pd.DataFrame(rows).T


def slices(L: pd.DataFrame, years=C.YEARS) -> pd.DataFrame:
    """Срезы ряда: kind ∈ {without_ticker, without_year}, key (бумага или год), m17 и d1 на оставшихся бумагах / годах."""
    t, wy = d1_loto(L, years), C.without_year(L, years)
    rows = [{"kind": "without_ticker", "key": k, "m17": float(t.loc[k, "m17_without"]), "d1": float(t.loc[k, "d1_without"])} for k in t.index]
    rows += [{"kind": "without_year", "key": str(y), "m17": float(wy.loc[y, "m17_without"]), "d1": float(wy.loc[y, "d1_without"])} for y in wy.index]
    return pd.DataFrame(rows)


def year_masks(dates, years=C.YEARS) -> np.ndarray:
    """Матрица T × Y из 0 и 1: дата t принадлежит году y (год — по дате прогноза, как `year` таблицы потерь)."""
    yr = pd.DatetimeIndex(dates).year.to_numpy()
    return np.stack([(yr == y).astype(float) for y in years], axis=1)


def d1_star(W: np.ndarray, A: np.ndarray, P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """D1* каждой выборки (W[i, t] — сколько раз дата t вошла в выборку i; A — потери, P — маска наличия, M — маски лет):
    годовое значение — сумма потерь строк года выборки / число этих строк (с кратностью); D1* — среднее по годам, где у выборки есть строки; нет ни одного года — NaN."""
    num = W @ (A.sum(axis=1)[:, None] * M)
    den = W @ (P.sum(axis=1)[:, None] * M)
    ok = den > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        year_val = np.where(ok, num / den, 0.0)
    n = ok.sum(axis=1)
    return np.where(n > 0, year_val.sum(axis=1) / np.maximum(n, 1), np.nan)
