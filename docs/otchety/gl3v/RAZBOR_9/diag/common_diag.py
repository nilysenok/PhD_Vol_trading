"""RAZBOR_9: общие функции быстрых диагностик (только чтение сохранённых рядов и RV dev).

Окно — dev: даты прогноза 2017–2021 и t⁺ ≤ 2021-12-31. Данные с датой > 2021-12-31 не читаются:
RV берётся из features_all.parquet со срезом date ≤ 2021-12-31 сразу после чтения.
М17 — среднее по 17 бумагам средних QLIKE бумаги (как models_v2/gl3v/common/m17.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
REGEN = ROOT / "data/regen/gl3v"
OUT = Path(__file__).resolve().parent / "out"
DEV_CUT = pd.Timestamp("2021-12-31")
FEATURES_DISS = ROOT / "moex_volatility/data/features/features_all.parquet"


def qlike(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def m17(df: pd.DataFrame, col: str = "q") -> float:
    return float(df.groupby("ticker")[col].mean().mean())


def daily_rv_dev() -> pd.DataFrame:
    """RV дня по бумаге, только даты ≤ 2021-12-31 (срез сразу после чтения)."""
    d = pd.read_parquet(FEATURES_DISS, columns=["date", "ticker", "rv"])
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"] <= DEV_CUT].sort_values(["ticker", "date"]).reset_index(drop=True)
    if d["date"].max() > DEV_CUT:
        raise SystemExit("утечка: дата > 2021-12-31")
    g = d.groupby("ticker", sort=False)["rv"]
    d["rv_m0"] = g.transform(lambda s: s.rolling(22).mean())
    d["rv_w0"] = g.transform(lambda s: s.rolling(5).mean())
    return d


def save(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(exist_ok=True)
    p = OUT / name
    df.to_csv(p, index=False, float_format="%.6g")
    return p


def oracle_mult_gain(df: pd.DataFrame, group: list[str]) -> float:
    """М17 после постоянного (задним числом) множителя c_g = mean(y/F) в каждой группе — потолок, не прогноз."""
    x = df.copy()
    x["r"] = x["y"] / x["f"]
    c = x.groupby(group)["r"].transform("mean")
    x["q"] = qlike(x["y"], x["f"] * c)
    return m17(x)
