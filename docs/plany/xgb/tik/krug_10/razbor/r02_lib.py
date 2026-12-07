"""Разбор К10: общие функции чтения строк (`r01_stroki.py`) и разложения М17 по строкам.
М17 (чтение А, full) = (1/17) · Σ_бумаг (1/n_t) · Σ_строк бумаги QLIKE — аддитивно по строкам: вклад строки = QLIKE / (17 · n_t). Поэтому разность М17 двух рядов
раскладывается точно по годам, бумагам и строкам (сумма вкладов = разность М17)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(os.environ.get("RAZBOR_OUT", "/tmp/razbor"))
PAIRS = os.environ.get("RAZBOR_SRC", "docs/plany/xgb/tik/krug_10/razbor")
BEST = {  # форма раздела (г) отчёта на h1: сверкой (r04) найдено, что у ВСЕХ опор числа (г) — форма T2v (у k-опор T2v = T2a, не T2c40/T2c45 из раздела «е»)
    "st": "T2v", "lpeg": "T2v", "lp62g": "T2v", "l062k": "T2v", "lpek": "T2v", "l062g": "T2v", "lp62k": "T2v"}


def load(stage: str, h: int, form: str) -> pd.DataFrame:
    """Строки чтения А (rv > 0, цель известна): ticker, date, year, rv, yhat, f; без отсечки по дате цели."""
    d = pd.read_parquet(R / f"stroki_{stage}_h{h}.parquet")
    d = d[d["rv"].notna() & d["tdate"].notna() & (d["rv"] > 0)].copy()
    d["f"] = d[f"f_{form}"]
    d["year"] = d["date"].dt.year
    d["loss"] = d["rv"] / d["f"] - np.log(d["rv"] / d["f"]) - 1.0
    n = d.groupby("ticker")["loss"].transform("size")
    d["w"] = d["loss"] / (17.0 * n)
    return d[["ticker", "date", "year", "rv", "yhat", "f", "loss", "w"]].reset_index(drop=True)


def m17(d: pd.DataFrame, years=None) -> float:
    """М17 по строкам (как `st26_metrika.mean_qlike`): среднее по бумагам среднего QLIKE бумаги за выбранные годы."""
    x = d if years is None else d[d["year"].isin(list(years))]
    return float(x.groupby("ticker")["loss"].mean().mean())


def diff_rows(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Строки, общие у двух рядов (ticker, date), с вкладом в разность М17 (b − a), где вклады считаются по ОБЩЕМУ набору (n_t — число общих строк)."""
    m = a.merge(b, on=["ticker", "date", "year", "rv"], suffixes=("_a", "_b"))
    n = m.groupby("ticker")["rv"].transform("size")
    m["dc"] = (m["loss_b"] - m["loss_a"]) / (17.0 * n)
    return m
