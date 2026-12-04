"""HARJ-GLAVA3: вклад года в М17 full (таблица 3.2) и строки таблицы 3.8 на общих ключах семи моделей. Определения метрик — функции проекта (`g3_metriki`), здесь только разложение и выбор строк.
М17 full = (1/17)·Σ_бумаг (1/n_бумаги)·Σ_строк бумаги QLIKE: сумма по годам аддитивна. Вклад года c_y = (1/17)·Σ_бумаг (Σ QLIKE бумаги в году y)/n_бумаги; вес года s_y = (1/17)·Σ_бумаг n_бумаги,y/n_бумаги; Σ c_y = М17 full, Σ s_y = 1.
Вклад в отклонение от цели G: c_y − s_y·G; Σ = М17 full − G (точно)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import evalq

from . import g3_konst as K, g3_metriki as M, g3_obshie as OB


def contrib(fr: pd.DataFrame, goal: float) -> pd.DataFrame:
    """По годам 2017–2025 (дата прогноза): вклад c, вес s, доля вклада в М17 full (%), вклад в отклонение от цели `goal`. Не сходится с М17 full до 1e-12 — ValueError."""
    d = M.clean(fr, K.YEARS)
    d["q"] = evalq.qlike(d["rv"].to_numpy(float), d["f"].to_numpy(float))
    d["y"] = d["date"].dt.year
    n_t = d.groupby("ticker").size()
    g = d.groupby(["ticker", "y"])["q"].agg(["sum", "size"]).reset_index()
    w = g["ticker"].map(n_t).to_numpy(float)
    g["c"], g["s"] = g["sum"] / w, g["size"] / w
    nt = len(n_t)
    t = g.groupby("y")[["c", "s"]].sum() / nt
    m = M.m17_years(fr, K.YEARS)
    if abs(t["c"].sum() - m) > 1e-12 or abs(t["s"].sum() - 1.0) > 1e-12:
        raise ValueError(f"вклады лет не складываются в М17 full: Σc = {t['c'].sum():.12f}, М17 = {m:.12f}, Σs = {t['s'].sum():.12f}")
    t["доля_%"] = 100.0 * t["c"] / t["c"].sum()
    t["вклад_в_откл"] = t["c"] - t["s"] * goal
    return t


def share_2022(fr: pd.DataFrame) -> dict:
    """Доля 2022 года в сумме квадратов ошибок (RV − F)² на уровнях (пул строк 2017–2025) и RMSE × 10⁴ без 2022 года."""
    d = M.clean(fr, K.YEARS)
    e2 = (d["rv"] - d["f"]) ** 2
    y22 = d["date"].dt.year == 2022
    return {"доля_2022_%": 100.0 * float(e2[y22].sum() / e2.sum()), "rmse_без_2022": M.level_metrics(fr, [y for y in K.YEARS if y != 2022])["rmse_e4"]}


def metrics_on_keys(fr: pd.DataFrame, keys: pd.MultiIndex, h: int) -> dict:
    """Метрики таблицы 3.8 на общих ключах `keys`: level_metrics + D1 (среднее девяти годовых пулов) + 2022. Нет ключа в ряде HAR-J — ValueError (пересечение обязано лежать в нём)."""
    c = OB.on_keys(fr[fr["rv"] > 0], keys)
    if len(c) != len(keys):
        raise ValueError(f"h{h}: общих ключей {len(keys)}, найдено в ряде HAR-J {len(c)}")
    x = M.level_metrics(c)
    x["D1"] = M.year_table(c, h).attrs["D1"]
    return x | share_2022(c)


def own_metrics(fr: pd.DataFrame, h: int) -> dict:
    """То же на собственных ключах ряда HAR-J (справочно): level_metrics + D1."""
    return M.level_metrics(fr) | {"D1": M.year_table(fr, h).attrs["D1"]}
