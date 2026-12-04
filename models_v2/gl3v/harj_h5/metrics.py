"""HARJ H5: метрики. Одно определение на проект: М17 = среднее по 17 бумагам от среднего дневных потерь бумаги за окно (`common.m17`), потери — `common.evalq.align` (QLIKE шкалы О; строки rv ≤ 0 исключены).
Два усреднения по годам не смешиваются: «по бумагам» (за год — среднее по 17 бумагам; `m17.m17_by_year`) и «по годам, как в таблице 3.2» (за год — пул строк года, итог — среднее девяти годовых: `evalq.by_year`, `evalq.d1`)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import evalq, m17

from . import spec as S

KEYS = ["date", "ticker"]


def years_of(window: str) -> tuple:
    return S.DEV_YEARS if window == "dev" else S.FULL_YEARS


def losses(frames: dict) -> pd.DataFrame:
    """Потери рядов на общем наборе строк (строгое выравнивание `evalq.align`: ключи и факт совпадают, иначе отказ)."""
    return evalq.align({k: v[["date", "ticker", "rv", "f"]] for k, v in frames.items()})


def common(frames: dict) -> dict:
    """Кадры, сведённые к пересечению ключей (date, ticker) — для разложения пути на общих строках."""
    idx = None
    for v in frames.values():
        k = pd.MultiIndex.from_frame(v[KEYS])
        idx = k if idx is None else idx.intersection(k)
    return {n: v[pd.MultiIndex.from_frame(v[KEYS]).isin(idx)].reset_index(drop=True) for n, v in frames.items()}


def m17_of(fr: pd.DataFrame, window: str) -> float:
    L = losses({"a": fr})
    return float(m17.m17(m17.per_ticker(L, ["a"], years_of(window)))["a"])


def m17_many(frames: dict, window: str) -> dict:
    """М17 нескольких рядов на ОБЩИХ строках (пересечение ключей); строк — в ключе `_n`."""
    cf = common(frames)
    L = losses(cf)
    q = m17.m17(m17.per_ticker(L, list(cf), years_of(window)))
    return {**{k: float(q[k]) for k in cf}, "_n": int(len(L))}


def yearly(fr: pd.DataFrame, window: str = "full") -> pd.DataFrame:
    """Годовые значения: pooled — пул строк года (как таблица 3.2), m17y — по бумагам, число строк и бумаг года."""
    L, ys = losses({"a": fr}), list(years_of(window))
    pooled = evalq.by_year(L, ["a"])["a"].loc[ys]
    yr, ny = m17.m17_by_year(L, ["a"], ys)
    n = L[L["year"].isin(ys)].groupby("year").size().loc[ys]
    return pd.DataFrame({"pooled": pooled, "m17y": yr["a"].loc[ys], "n_rows": n, "n_tickers": ny.loc[ys]})


def totals(fr: pd.DataFrame, window: str = "full") -> dict:
    """Итоги двух усреднений: D1 (среднее годовых pooled) и среднее годовых M17_y — разные величины; М17 за окно (бумага → все годы) — третья."""
    y, L = yearly(fr, window), losses({"a": fr})
    return {"d1": float(evalq.d1(L, ["a"], list(years_of(window)))["a"]), "mean_m17y": float(y["m17y"].mean()), "m17": m17_of(fr, window)}


def repl_share(fr: pd.DataFrame) -> float | None:
    """Доля заменённых фильтром прогнозов, % (None — у ступеней без фильтра)."""
    return float(100.0 * fr["repl"].mean()) if "repl" in fr.columns and fr["repl"].any() else (0.0 if "repl" in fr.columns else None)


def reserve_pct(q: float | None) -> float | None:
    """Запас к цели, % от цели: (цель − М17)/цель·100; отрицательный — цель не проходит."""
    return None if q is None else 100.0 * (S.TARGET - q) / S.TARGET


def in_corridor(q: float | None) -> bool | None:
    return None if q is None else S.CORRIDOR[0] <= q <= S.CORRIDOR[1]
