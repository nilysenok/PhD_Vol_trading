"""Определения рядов и дневных потерь пакета. QLIKE — `common.evalq.qlike` (второго определения нет).

Потеря версии: h1 и h22 — QLIKE ряда `f`; h5 — среднее по зёрнам QLIKE каждого зерна (не QLIKE геометрического среднего зёрен: числа различаются, тест ловит подмену).
Строки rv ≤ 0 остаются в файле, `loss` пусто. `step` — год даты прогноза (расписание обучения версии — в README).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_nhry import spec

SERIES_COLS = ["ticker", "date", "tp", "f", "rv", "step", "versiya"]


def qlike_col(rv, f) -> np.ndarray:
    """QLIKE строк; пусто (NaN), где rv ≤ 0."""
    rv, f = np.asarray(rv, float), np.asarray(f, float)
    out = np.full(len(rv), np.nan)
    ok = rv > 0
    out[ok] = evalq.qlike(rv[ok], f[ok])
    return out


def geo_of_seeds(seeds: pd.DataFrame, fcol: str) -> pd.DataFrame:
    """Ряд `f` = exp(среднее ln прогноза зёрен) по ключу (ticker, date); rv и tp — общие, расхождение между зёрнами — отказ."""
    g = seeds.groupby(["ticker", "date"], sort=True)
    if (g["rv"].nunique() != 1).any() or (g["tp"].nunique() != 1).any():
        raise ValueError("зёрна расходятся по rv или tp")
    if (g.size() != len(spec.SEEDS)).any():
        raise ValueError("у ключа не все зёрна")
    out = g.agg(rv=("rv", "first"), tp=("tp", "first")).reset_index()
    out["f"] = np.exp(g[fcol].apply(lambda x: np.log(x.to_numpy(float)).mean()).to_numpy())
    return out


def seed_loss(seeds: pd.DataFrame, fcol: str) -> pd.Series:
    """Потеря строки h5 = среднее по зёрнам QLIKE зерна; индекс — (ticker, date)."""
    s = seeds.assign(_l=qlike_col(seeds["rv"], seeds[fcol]))
    return s.groupby(["ticker", "date"], sort=True)["_l"].apply(lambda x: x.to_numpy(float).mean())


def series(df: pd.DataFrame, versiya: str, rol: bool = False) -> pd.DataFrame:
    """Ряд пакета: схема `ticker, date, tp, f, rv, step, versiya` (+`rol` у теста 2019); строки отсортированы по (ticker, date)."""
    d = df.copy()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    spec.check_limit(d)
    d["step"], d["versiya"] = d["date"].dt.year.astype("int64"), versiya
    if rol:
        d["rol"] = np.where(d["date"].dt.year == 2019, "test2019", "val2018")
    cols = SERIES_COLS + (["rol"] if rol else [])
    return d[cols].sort_values(["ticker", "date"]).reset_index(drop=True)


def poteri(ser: pd.DataFrame, loss: np.ndarray | None = None) -> pd.DataFrame:
    """Файл потерь: ряд + `loss`, `god`, `v_m17` (строка входит в М17, чтение А), `tp_le_2025` (чтение Б); у теста 2019 — плюс `v_val18` (валидация 2018, цель ≤ 31.12.2018)."""
    d = ser.copy()
    d["loss"] = qlike_col(d["rv"], d["f"]) if loss is None else np.asarray(loss, float)
    d["god"] = d["date"].dt.year.astype("int64")
    d["tp_le_2025"] = d["tp"] <= spec.END_B
    if "rol" in d:
        d["v_m17"] = (d["rol"] == "test2019") & (d["rv"] > 0)
        d["v_val18"] = (d["rol"] == "val2018") & (d["rv"] > 0) & (d["tp"] <= spec.VAL_LAST)
    else:
        d["v_m17"] = (d["god"] <= spec.END_A) & (d["rv"] > 0)
    if not np.isfinite(d.loc[d["rv"] > 0, "loss"]).all():
        raise ValueError("потеря не конечна на строке rv > 0")
    tail = ["loss", "god", "v_m17", "tp_le_2025"] + (["v_val18"] if "rol" in d else [])
    return d[list(ser.columns) + tail]


def m17(p: pd.DataFrame, reading: str = "A", col: str = "v_m17") -> float:
    """М17 по файлу потерь: среднее по бумагам среднего `loss` бумаги среди строк `col`; чтение Б — плюс `tp_le_2025`."""
    m = p[col] & (p["tp_le_2025"] if reading == "B" else True)
    by = p[m].groupby("ticker")["loss"].mean()
    if len(by) != 17:
        raise ValueError(f"бумаг {len(by)} из 17")
    return float(by.mean())
