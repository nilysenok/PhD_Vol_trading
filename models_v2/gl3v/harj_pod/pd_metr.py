"""HARJ-POD: числа клетки и мера близости. Одно определение М17 — функции проекта (`harj_h1.metr`, `common.m17`, `common.evalq`). Шесть чисел: М17 full (по дате прогноза 2017–2025) и М17 теста 2019
(отдельный прогон) при h = 1, 5, 22. Отклонение — (число − цель)/цель, %, в полной точности; D — наибольшее по модулю из шести (правило журнала «Блок 4», п. 1–4)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.harj_h1 import metr as M1

from . import pd_spec as S

EPS_BAND = 1e-9  # допуск сравнения с планкой (шум плавающей точки), п.п.


def _with(fr: pd.DataFrame, nof: bool) -> pd.DataFrame:
    return fr.assign(f=fr["f_nof"]) if nof else fr


def m17_window(fr: pd.DataFrame, window: str, nof: bool = False) -> float:
    """М17 окна dev (цель ≤ 31.12.2021) или full; nof — справочно, прогноз без замен фильтром там, где ŷ > 0."""
    return M1.m17_of(_with(fr, nof)[["date", "ticker", "rv", "f", "tp"]], window)


def m17_years(fr: pd.DataFrame, years, nof: bool = False) -> float:
    """М17 за явные годы даты прогноза (тест 2019 — [2019], валидация — [2018]); строки rv ≤ 0 исключает `align`."""
    d = _with(fr, nof)[["date", "ticker", "rv", "f"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"].dt.year.isin(list(years))].reset_index(drop=True)
    return float(m17.m17(m17.per_ticker(evalq.align({"a": d}), ["a"], list(years)))["a"])


def d1_full(fr: pd.DataFrame) -> float:
    """Среднее девяти годовых (пул строк года, таблица 3.2) — справочно."""
    return float(M1.by_year_tables(fr[["date", "ticker", "rv", "f", "tp"]], "full")["D1"])


def repl_year(fr: pd.DataFrame, year: int | None = None) -> int:
    d = pd.to_datetime(fr["date"]).dt.year
    return int(fr["repl"][d == year].sum()) if year else int(fr["repl"].sum())


def pct(x: float, goal: float) -> float:
    return 100.0 * (x - goal) / goal


def deviations(full: dict, test: dict) -> dict:
    """{('F', h) | ('T', h): отклонение, %} — шесть чисел."""
    return {**{("F", h): pct(full[h], S.FULL_GOAL[h]) for h in S.HORIZONS}, **{("T", h): pct(test[h], S.TEST_GOAL[h]) for h in S.HORIZONS}}


def dist(full: dict, test: dict) -> float:
    """D — наибольшее по модулю отклонение из ШЕСТИ чисел."""
    return max(abs(v) for v in deviations(full, test).values())


def dist_h(full: dict, test: dict, h: int) -> float:
    """D_h = max(|откл. full_h|, |откл. теста_h|) — для второй картины по горизонтам."""
    return max(abs(pct(full[h], S.FULL_GOAL[h])), abs(pct(test[h], S.TEST_GOAL[h])))


def r_value(dev: dict) -> float:
    """R = Σ_h М17_dev(h) / цель_full_h (как в кругах 3–5)."""
    return sum(dev[h] / S.FULL_GOAL[h] for h in S.HORIZONS)


def band(d: float) -> int:
    """Достигнутая планка: 3 — D ≤ 2 %, 2 — D ≤ 3 %, 1 — D ≤ 5 %, 0 — ни одной."""
    return sum(d <= b + EPS_BAND for b in S.BANDS)
