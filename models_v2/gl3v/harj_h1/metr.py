"""HARJ-H1: метрики. Одно определение М17 — функции проекта (`common.evalq.align`, `common.m17`): QLIKE бумаги — среднее дневных потерь бумаги по строкам окна, затем среднее по 17 бумагам.
Окно по ГОДУ ДАТЫ ПРОГНОЗА: dev — 2017…2021, full — 2017…2025 (определение проекта; 2026 в метрику не входит). Строки с rv ≤ 0 исключаются `align` у всех рядов одинаково (4 строки на full)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import evalq, m17

from . import spec as S

YEARS = {"dev": S.DEV_YEARS, "full": S.FULL_YEARS}


def clip(df: pd.DataFrame, window: str) -> pd.DataFrame:
    """Строки с годом даты прогноза внутри окна (2026 и позже отброшено до любой потери)."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"].dt.year.isin(YEARS[window])]
    if window == "dev" and "tp" in d.columns:  # dev — цель не позже 31.12.2021 (ряды полной панели содержат цели 2022 года)
        d = d[pd.to_datetime(d["tp"]) <= pd.Timestamp(f"{S.DEV_YEARS[-1]}-12-31")]
    return d.reset_index(drop=True)


def losses(frames: dict, window: str) -> pd.DataFrame:
    """Таблица потерь рядов на общих строках окна: ключи обязаны совпасть (`evalq.align` — строгое выравнивание)."""
    return evalq.align({k: clip(v, window)[["date", "ticker", "rv", "f"]] for k, v in frames.items()})


def m17_of(df: pd.DataFrame, window: str) -> float:
    L = losses({"a": df}, window)
    return float(m17.m17(m17.per_ticker(L, ["a"], YEARS[window]))["a"])


def common_keys(frames: dict) -> dict:
    """Пересечение ключей (дата, бумага) рядов: для разложения пути на общих строках. Факт rv обязан совпасть (проверяет `align`)."""
    keys = None
    for df in frames.values():
        k = pd.MultiIndex.from_frame(df[["date", "ticker"]])
        keys = k if keys is None else keys.intersection(k)
    return {n: df.set_index(["date", "ticker"]).loc[keys].reset_index() for n, df in frames.items()}


def by_year_tables(df: pd.DataFrame, window: str = "full") -> dict:
    """Два усреднения по годам. «По бумагам» — М17 года: среднее по 17 бумагам средних потерь бумаги за год; итог — М17 окна проекта (пул строк бумаги по всем годам).
    «По годам» (таблица 3.2) — `evalq.by_year` (пул строк года) и итог D1 = простое среднее годовых (`evalq.d1`)."""
    L = losses({"a": df}, window)
    ys = YEARS[window]
    ym, cnt = m17.m17_by_year(L, ["a"], ys)
    py = evalq.by_year(L, ["a"])["a"]
    return {"M17_year": ym["a"], "n_tickers": cnt, "pooled_year": py.loc[list(ys)], "M17_window": float(m17.m17(m17.per_ticker(L, ["a"], ys))["a"]),
            "M17_mean_of_years": float(ym["a"].mean()), "D1": float(evalq.d1(L, ["a"], ys)["a"]), "n_rows": int(len(L))}


def path_delta(before: float, after: float, total: float) -> dict:
    """Шаг пути: Δ = после − до; Δ % от «до»; доля пути = Δ / total (total — Δ всего пути)."""
    d = after - before
    return {"delta": d, "delta_pct": 100.0 * d / before, "share_pct": 100.0 * d / total}
